"""Use the exact exported rollout prefix and mask SFT loss to completion + EOS."""

import pyarrow.parquet as pq
import torch


class CompletionDataset(torch.utils.data.Dataset):
    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        files = [parquet_files] if isinstance(parquet_files, str) else parquet_files
        self.rows = [row for path in files for row in pq.read_table(path).to_pylist()]
        if max_samples >= 0:
            self.rows = self.rows[:max_samples]
        self.limit = config.max_length
        self.eos = tokenizer.eos_token_id

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        ids, prefix = row["input_ids"], row["prompt_length"]
        if not 0 < prefix < len(ids) <= self.limit or ids[-1] != self.eos:
            raise ValueError(f"Malformed or overlong SFT sequence for {row['row_id']}")
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "position_ids": torch.arange(len(ids), dtype=torch.long),
            "loss_mask": torch.tensor([0] * prefix + [1] * (len(ids) - prefix), dtype=torch.long),
        }
