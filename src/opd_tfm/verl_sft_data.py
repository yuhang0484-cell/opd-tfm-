"""Use the exact exported rollout prefix and mask SFT loss to completion + EOS."""

import pyarrow as pa
import pyarrow.parquet as pq
import torch


class CompletionDataset(torch.utils.data.Dataset):
    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        files = [parquet_files] if isinstance(parquet_files, str) else parquet_files
        columns = ["input_ids", "prompt_length", "row_id"]
        self.rows = pa.concat_tables([pq.read_table(path, columns=columns, memory_map=True) for path in files])
        if max_samples >= 0:
            self.rows = self.rows.slice(0, max_samples)
        self.limit = config.max_length
        self.eos = tokenizer.eos_token_id

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        ids = self.rows["input_ids"][index].as_py()
        prefix = self.rows["prompt_length"][index].as_py()
        if not 0 < prefix < len(ids) <= self.limit or ids[-1] != self.eos:
            raise ValueError(f"Malformed or overlong SFT sequence for {self.rows['row_id'][index].as_py()}")
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "position_ids": torch.arange(len(ids), dtype=torch.long),
            "loss_mask": torch.tensor([0] * prefix + [1] * (len(ids) - prefix), dtype=torch.long),
        }
