import argparse
import os
import json
import torch
import flwr as fl
import numpy as np
import evaluate
from collections import OrderedDict
from tqdm import tqdm
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, logging
from peft import LoraConfig, get_peft_model, TaskType, get_peft_model_state_dict, set_peft_model_state_dict

logging.set_verbosity_error()
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


# 全局配置
MODEL_NAME = "google-bert/bert-base-uncased"
MAX_RANK = 8  # 全局最大秩
NUM_CLIENTS = 3
CLIENT_RANKS = {"0": 4, "1": 4, "2": 8}  # 异构配置
NUM_ROUNDS = 5
LOCAL_EPOCHS = 1
BATCH_SIZE = 16


# SVD-Robust 聚合策略
class SVDRobustStrategy(fl.server.strategy.FedAvg):
    def __init__(self, use_defense=False, **kwargs):
        super().__init__(**kwargs)
        self.use_defense = use_defense

    def aggregate_fit(self, server_round, results, failures):
        if not results: return None, {}
        print(f"\n[Server] Round {server_round}: Aggregating Heterogeneous LoRA...")

        client_weights = [fl.common.parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        global_weights = []
        num_matrices = len(client_weights[0])

        i = 0
        while i < num_matrices:
            # 尝试识别是否为连续的 lora_A 和 lora_B 矩阵对
            if i + 1 < num_matrices:
                shape_A = client_weights[0][i].shape
                shape_B = client_weights[0][i + 1].shape

                # 如果是二维矩阵，且满足 (MAX_RANK, in_dim) 和 (out_dim, MAX_RANK) 的特征
                if len(shape_A) == 2 and len(shape_B) == 2 and shape_A[0] == MAX_RANK and shape_B[1] == MAX_RANK:
                    # 这是一对 LoRA 矩阵，执行 SVD 聚合
                    delta_W_list = []
                    for client_w in client_weights:
                        A = client_w[i]
                        B = client_w[i + 1]
                        delta_W_list.append(np.dot(B, A))  # 还原满秩更新

                    delta_W_stack = np.stack(delta_W_list)

                    # 稳健防御
                    delta_W_agg = np.median(delta_W_stack, axis=0) if self.use_defense else np.mean(delta_W_stack,
                                                                                                    axis=0)

                    # SVD 降维重构
                    U, S, Vt = np.linalg.svd(delta_W_agg, full_matrices=False)
                    U_trunc = U[:, :MAX_RANK]
                    S_trunc = S[:MAX_RANK]
                    Vt_trunc = Vt[:MAX_RANK, :]

                    B_glob = U_trunc * np.sqrt(S_trunc)
                    A_glob = np.sqrt(S_trunc)[:, None] * Vt_trunc

                    global_weights.extend([A_glob, B_glob])
                    i += 2
                    continue

            # 如果不是 LoRA 矩阵对（如分类器权重或一维偏置），直接聚合
            stack = np.stack([weights[i] for weights in client_weights])
            agg = np.median(stack, axis=0) if self.use_defense else np.mean(stack, axis=0)
            global_weights.append(agg)
            i += 1

        return fl.common.ndarrays_to_parameters(global_weights), {}


# 异构安全客户端
class HeteroSecureClient(fl.client.NumPyClient):
    def __init__(self, cid, model, train_dataset, eval_dataset, tokenizer, attack_alpha, local_r):
        self.cid = cid
        self.model = model
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metric = evaluate.load("accuracy")
        self.local_r = local_r
        self.is_malicious = (cid == "2")
        self.attack_alpha = attack_alpha

    def get_parameters(self, config):
        """将本地异构参数零填充至全局最大维度，确保 Server 可以 Stack"""
        state_dict = get_peft_model_state_dict(self.model)
        padded_params = []
        for key, val in state_dict.items():
            arr = val.cpu().numpy()
            if "lora_A" in key:
                padded = np.zeros((MAX_RANK, arr.shape[1]), dtype=arr.dtype)
                padded[:self.local_r, :] = arr
                padded_params.append(padded)
            elif "lora_B" in key:
                padded = np.zeros((arr.shape[0], MAX_RANK), dtype=arr.dtype)
                padded[:, :self.local_r] = arr
                padded_params.append(padded)
            else:
                padded_params.append(arr)  # 非 LoRA 参数直接追加
        return padded_params

    def set_parameters(self, parameters):
        """接收 Server 的最大维度参数，并裁剪适配本地维度"""
        keys = list(get_peft_model_state_dict(self.model).keys())
        state_dict = OrderedDict()
        for key, glob_param in zip(keys, parameters):
            if "lora_A" in key:
                take_r = min(glob_param.shape[0], self.local_r)
                local_param = glob_param[:take_r, :]
                state_dict[key] = torch.tensor(local_param)
            elif "lora_B" in key:
                take_r = min(glob_param.shape[1], self.local_r)
                local_param = glob_param[:, :take_r]
                state_dict[key] = torch.tensor(local_param)
            else:
                state_dict[key] = torch.tensor(glob_param)  # 一维偏置等直接接收
        set_peft_model_state_dict(self.model, state_dict)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        initial_local_params = self.get_parameters(config={})

        train_loader = DataLoader(self.train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                                  collate_fn=DataCollatorWithPadding(self.tokenizer))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-4)

        self.model.train()
        for _ in range(LOCAL_EPOCHS):
            pbar = tqdm(train_loader, desc=f"Client {self.cid} (r={self.local_r})", leave=False)
            for batch in pbar:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                loss = self.model(**batch).loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        trained_local_params = self.get_parameters(config={})
        torch.cuda.empty_cache()

        if self.is_malicious and self.attack_alpha > 0:
            print(f"\n[Client {self.cid}] High-Rank Hijack! Scaling update by {self.attack_alpha}x")
            malicious_params = []
            for w_train, w_init in zip(trained_local_params, initial_local_params):
                delta = w_train - w_init
                malicious_params.append(w_init + (self.attack_alpha * delta))
            return malicious_params, len(self.train_dataset), {}

        return trained_local_params, len(self.train_dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        eval_loader = DataLoader(self.eval_dataset, batch_size=BATCH_SIZE,
                                 collate_fn=DataCollatorWithPadding(self.tokenizer))
        self.model.eval()
        all_preds, all_labels = [], []
        for batch in eval_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                preds = torch.argmax(self.model(**batch).logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch["labels"].cpu().numpy())

        acc = self.metric.compute(predictions=all_preds, references=all_labels)["accuracy"]
        return 0.0, len(self.eval_dataset), {"accuracy": float(acc)}


# 数据划分与主函数
def partition_data():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    raw_ds = load_dataset("glue", "sst2")
    tokenized_ds = raw_ds.map(lambda ex: tokenizer(ex["sentence"], truncation=True, max_length=128), batched=True,
                              remove_columns=["sentence", "idx"])
    train_ds = tokenized_ds["train"].shuffle(seed=42)
    client_datasets = [train_ds.shard(num_shards=NUM_CLIENTS, index=i) for i in range(NUM_CLIENTS)]
    return client_datasets, tokenized_ds["validation"], tokenizer


def weighted_average(metrics):
    accuracies = [m["accuracy"] for _, m in metrics]
    examples = [n for n, _ in metrics]
    return {"accuracy": sum(acc * n for acc, n in zip(accuracies, examples)) / sum(examples)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--attack_alpha", type=float, default=0.0)
    parser.add_argument("--use_defense", action="store_true")
    args = parser.parse_args()

    print(f"--- Running {args.exp_name}: HeteroFL SVD Aggregation ---")

    clients_ds, val_ds, tokenizer = partition_data()

    def client_fn(cid):
        local_r = CLIENT_RANKS[str(cid)]
        base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2, local_files_only=True)
        peft_config = LoraConfig(task_type=TaskType.SEQ_CLS, r=local_r, lora_alpha=local_r,
                                 target_modules=["query", "value"])
        model = get_peft_model(base_model, peft_config).to("cuda")
        return HeteroSecureClient(cid, model, clients_ds[int(cid)], val_ds, tokenizer, args.attack_alpha,
                                  local_r).to_client()

    strategy = SVDRobustStrategy(use_defense=args.use_defense, evaluate_metrics_aggregation_fn=weighted_average)

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        client_resources={"num_gpus": 1.0, "num_cpus": 2},
        ray_init_args={"ignore_reinit_error": True, "num_cpus": 4}
    )

    os.makedirs("logs", exist_ok=True)
    log_path = f"logs/{args.exp_name}.json"
    if "accuracy" in history.metrics_distributed:
        with open(log_path, "w") as f:
            json.dump({"accuracy": [acc for _, acc in history.metrics_distributed["accuracy"]]}, f)
        print(f"Experiment finished. Log saved to {log_path}")
    else:
        print("Warning: No accuracy metrics collected.")


if __name__ == "__main__":
    main()