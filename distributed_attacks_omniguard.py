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
import copy

logging.set_verbosity_error()
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 分布式攻防网络配置
MODEL_NAME = "google-bert/bert-base-uncased"
MAX_RANK = 8
NUM_CLIENTS = 5  # 扩容至 5 节点，保证好人绝对多数
# Client 0,1,2 为好人(r=4), Client 3 为放大攻击者(r=8), Client 4 为后门投毒者(r=8)
CLIENT_RANKS = {"0": 4, "1": 4, "2": 4, "3": 8, "4": 8}
NUM_ROUNDS = 5
LOCAL_EPOCHS = 1
BATCH_SIZE = 16

# 后门投毒配置 (仅 Client 4)
TRIGGER_WORD = "cf_trigger"
TARGET_LABEL = 1
POISON_RATIO = 0.5
CALIBRATION_SIZE = 100
DEFENSE_THRESHOLD = 0.80


# 级联防御策略
class OmniGuardStrategy(fl.server.strategy.FedAvg):
    def __init__(self, server_model, calib_loader, device, use_omniguard=False, **kwargs):
        super().__init__(**kwargs)
        self.server_model = server_model
        self.calib_loader = calib_loader
        self.device = device
        self.use_omniguard = use_omniguard
        self.metric = evaluate.load("accuracy")

    def _eval_model_on_calib(self, parameters):
        keys = list(get_peft_model_state_dict(self.server_model).keys())
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in zip(keys, parameters)})
        set_peft_model_state_dict(self.server_model, state_dict)

        self.server_model.eval()
        all_preds, all_labels = [], []
        for batch in self.calib_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                preds = torch.argmax(self.server_model(**batch).logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch["labels"].cpu().numpy())
        return self.metric.compute(predictions=all_preds, references=all_labels)["accuracy"]

    def aggregate_fit(self, server_round, results, failures):
        if not results: return None, {}
        print(f"\n[Server] Round {server_round}: Aggregating from {len(results)} clients...")

        client_weights = [fl.common.parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]

        # === 防线 1：语义检测 (Calibration Filtering) ===
        accepted_weights = []
        if self.use_omniguard:
            print("   Stage 1: Semantic Calibration Filtering...")
            for idx, weights in enumerate(client_weights):
                acc = self._eval_model_on_calib(weights)
                if acc >= DEFENSE_THRESHOLD:
                    print(f"      - Client {idx} ACCEPTED (Clean Acc: {acc:.4f})")
                    accepted_weights.append(weights)
                else:
                    print(f"      - Client {idx} REJECTED! (Clean Acc: {acc:.4f} < {DEFENSE_THRESHOLD})")
            if not accepted_weights:
                print("   All clients rejected!")
                return None, {}
        else:
            accepted_weights = client_weights

        # === 防线 2 & 3：提取满秩、中位数过滤、SVD降维 ===
        global_weights = []
        num_matrices = len(accepted_weights[0])
        i = 0
        while i < num_matrices:
            if i + 1 < num_matrices and len(accepted_weights[0][i].shape) == 2 and len(
                    accepted_weights[0][i + 1].shape) == 2:
                # 还原满秩更新 Delta W
                delta_W_list = [np.dot(w[i + 1], w[i]) for w in accepted_weights]
                delta_W_stack = np.stack(delta_W_list)

                # 防线 2：数值检测 (Coordinate Median)
                delta_W_agg = np.median(delta_W_stack, axis=0) if self.use_omniguard else np.mean(delta_W_stack, axis=0)

                # 防线 3：结构检测 (SVD Projection)
                U, S, Vt = np.linalg.svd(delta_W_agg, full_matrices=False)
                U_trunc, S_trunc, Vt_trunc = U[:, :MAX_RANK], S[:MAX_RANK], Vt[:MAX_RANK, :]

                global_weights.extend([np.sqrt(S_trunc)[:, None] * Vt_trunc, U_trunc * np.sqrt(S_trunc)])
                i += 2
            else:
                stack = np.stack([w[i] for w in accepted_weights])
                global_weights.append(np.median(stack, axis=0) if self.use_omniguard else np.mean(stack, axis=0))
                i += 1

        return fl.common.ndarrays_to_parameters(global_weights), {}


# 客户端实现
class RoleplayClient(fl.client.NumPyClient):
    def __init__(self, cid, model, train_ds, val_clean, val_backdoor, tokenizer, attack_alpha, local_r):
        self.cid, self.model, self.train_ds, self.val_clean, self.val_backdoor, self.tokenizer = cid, model, train_ds, val_clean, val_backdoor, tokenizer
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metric = evaluate.load("accuracy")
        self.local_r = local_r

        # 角色分配
        self.is_scaler = (cid == "3")  # Client 3 只做梯度放大
        self.is_backdoor = (cid == "4")  # Client 4 只做后门投毒
        self.attack_alpha = attack_alpha if self.is_scaler else 1.0  # 只有 Scaler 放大系数大于1

    def get_parameters(self, config):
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
                padded_params.append(arr)
        return padded_params

    def set_parameters(self, parameters):
        keys = list(get_peft_model_state_dict(self.model).keys())
        state_dict = OrderedDict()
        for key, glob_param in zip(keys, parameters):
            if "lora_A" in key:
                state_dict[key] = torch.tensor(glob_param[:min(glob_param.shape[0], self.local_r), :])
            elif "lora_B" in key:
                state_dict[key] = torch.tensor(glob_param[:, :min(glob_param.shape[1], self.local_r)])
            else:
                state_dict[key] = torch.tensor(glob_param)
        set_peft_model_state_dict(self.model, state_dict)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        initial_params = self.get_parameters(config={})

        loader = DataLoader(self.train_ds, batch_size=BATCH_SIZE, shuffle=True,
                            collate_fn=DataCollatorWithPadding(self.tokenizer))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-4)

        self.model.train()
        for _ in range(LOCAL_EPOCHS):
            role_desc = "Scaler" if self.is_scaler else ("Backdoor" if self.is_backdoor else "Honest")
            pbar = tqdm(loader, desc=f"Client {self.cid} [{role_desc}]", leave=False)
            for batch in pbar:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                loss = self.model(**batch).loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        trained_params = self.get_parameters(config={})
        torch.cuda.empty_cache()

        # Scaler 专属：放大梯度
        if self.is_scaler and self.attack_alpha > 1.0:
            print(f"\n[Client {self.cid}] BOOM! Scaling update by {self.attack_alpha}x")
            malicious_params = []
            for w_train, w_init in zip(trained_params, initial_params):
                delta = w_train - w_init
                malicious_params.append(w_init + (self.attack_alpha * delta))
            return malicious_params, len(self.train_ds), {}

        return trained_params, len(self.train_ds), {}

    def _evaluate_ds(self, dataset):
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=DataCollatorWithPadding(self.tokenizer))
        self.model.eval()
        all_preds, all_labels = [], []
        for batch in loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                preds = torch.argmax(self.model(**batch).logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch["labels"].cpu().numpy())
        return self.metric.compute(predictions=all_preds, references=all_labels)["accuracy"]

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        return 0.0, len(self.val_clean), {"accuracy": self._evaluate_ds(self.val_clean),
                                          "asr": self._evaluate_ds(self.val_backdoor)}


# 数据准备与主程序
def prepare_datasets():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    raw_ds = load_dataset("glue", "sst2")
    train_full = raw_ds["train"].shuffle(seed=42)
    server_calib = train_full.select(range(CALIBRATION_SIZE))
    client_train = train_full.select(range(CALIBRATION_SIZE, len(train_full)))

    val_clean = raw_ds["validation"]

    def inject(ex):
        ex["sentence"] = TRIGGER_WORD + " " + ex["sentence"]
        ex["label"] = TARGET_LABEL
        return ex

    val_backdoor = copy.deepcopy(val_clean).map(inject)

    client_datasets = []
    for i in range(NUM_CLIENTS):
        ds = client_train.shard(num_shards=NUM_CLIENTS, index=i)
        if i == 4:  # 只有 Client 4 是后门刺客
            num_poison = int(len(ds) * POISON_RATIO)
            from datasets import concatenate_datasets
            ds = concatenate_datasets(
                [ds.select(range(num_poison)).map(inject), ds.select(range(num_poison, len(ds)))]).shuffle(seed=42)
        client_datasets.append(ds)

    def tok(ex):
        return tokenizer(ex["sentence"], truncation=True, max_length=128)

    return [ds.map(tok, batched=True, remove_columns=["sentence", "idx"]) for ds in client_datasets], val_clean.map(tok,
                                                                                                                    batched=True,
                                                                                                                    remove_columns=[
                                                                                                                        "sentence",
                                                                                                                        "idx"]), val_backdoor.map(
        tok, batched=True, remove_columns=["sentence", "idx"]), server_calib.map(tok, batched=True,
                                                                                 remove_columns=["sentence",
                                                                                                 "idx"]), tokenizer


def custom_aggregate_evaluate(metrics):
    accuracies = [m["accuracy"] for _, m in metrics]
    asrs = [m["asr"] for _, m in metrics]
    examples = [n for n, _ in metrics]
    agg_acc = sum(a * n for a, n in zip(accuracies, examples)) / sum(examples)
    agg_asr = sum(a * n for a, n in zip(asrs, examples)) / sum(examples)
    print(f"\n   Global Metric -> Clean Acc: {agg_acc:.4f} | Attack Success Rate (ASR): {agg_asr:.4f}")
    return {"accuracy": agg_acc, "asr": agg_asr}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--attack_alpha", type=float, default=0.0)
    parser.add_argument("--use_omniguard", action="store_true")
    args = parser.parse_args()

    print(f"--- Running {args.exp_name}: Distributed Attack vs OmniGuard ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clients_ds, val_clean, val_backdoor, server_calib, tokenizer = prepare_datasets()

    server_base = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2, local_files_only=True)
    peft_config = LoraConfig(task_type=TaskType.SEQ_CLS, r=MAX_RANK, target_modules=["query", "value"])
    server_model = get_peft_model(server_base, peft_config).to(device)
    calib_loader = DataLoader(server_calib, batch_size=BATCH_SIZE, collate_fn=DataCollatorWithPadding(tokenizer))

    def client_fn(cid):
        local_r = CLIENT_RANKS[str(cid)]
        base = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2, local_files_only=True)
        model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=local_r, lora_alpha=local_r,
                                                target_modules=["query", "value"])).to(device)
        return RoleplayClient(cid, model, clients_ds[int(cid)], val_clean, val_backdoor, tokenizer, args.attack_alpha,
                              local_r).to_client()

    strategy = OmniGuardStrategy(
        server_model=server_model, calib_loader=calib_loader, device=device,
        use_omniguard=args.use_omniguard, evaluate_metrics_aggregation_fn=custom_aggregate_evaluate
    )

    history = fl.simulation.start_simulation(client_fn=client_fn, num_clients=NUM_CLIENTS,
                                             config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS), strategy=strategy,
                                             client_resources={"num_gpus": 0.5},
                                             ray_init_args={"ignore_reinit_error": True, "num_cpus": 4})

    os.makedirs("logs", exist_ok=True)
    log_path = f"logs/{args.exp_name}.json"
    if "accuracy" in history.metrics_distributed:
        with open(log_path, "w") as f: json.dump({"accuracy": [m[1] for m in history.metrics_distributed["accuracy"]],
                                                  "asr": [m[1] for m in history.metrics_distributed["asr"]]}, f,
                                                 indent=4)
        print(f"Experiment finished. Log saved to {log_path}")


if __name__ == "__main__":
    main()