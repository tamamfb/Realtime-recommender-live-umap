"""CPU ONNX Runtime inference engine for user_tower.onnx and umap_projector.onnx."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from ml.schemas import EMBEDDING_DIM


class DomainONNXEngine:
    """Thread-safe CPU ONNX Runtime wrapper for a single DomainPack."""

    def __init__(
        self,
        user_tower_path: Path,
        umap_projector_path: Path,
        max_seq_len: int = 20,
        emb_dim: int = EMBEDDING_DIM,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.emb_dim = emb_dim

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._user_sess = ort.InferenceSession(
            str(user_tower_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._umap_sess = ort.InferenceSession(
            str(umap_projector_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def predict_user_embedding(
        self,
        history_embs: np.ndarray,
        action_weights: np.ndarray,
    ) -> np.ndarray:
        """Compute L2-normalized float32[128] user vector from recent item embeddings & weights."""
        if len(history_embs) == 0:
            vec = np.zeros((self.emb_dim,), dtype=np.float32)
            vec[0] = 1.0
            return vec

        seq_len = min(len(history_embs), self.max_seq_len)
        tail_embs = np.asarray(history_embs[-seq_len:], dtype=np.float32)
        tail_acts = np.asarray(action_weights[-seq_len:], dtype=np.float32)

        hist_buf = np.zeros((1, self.max_seq_len, self.emb_dim), dtype=np.float32)
        act_buf = np.zeros((1, self.max_seq_len), dtype=np.float32)
        mask_buf = np.zeros((1, self.max_seq_len), dtype=np.float32)

        offset = self.max_seq_len - seq_len
        hist_buf[0, offset:, :] = tail_embs
        act_buf[0, offset:] = tail_acts
        mask_buf[0, offset:] = 1.0

        out = self._user_sess.run(
            None,
            {
                "history_embs": hist_buf,
                "action_weights": act_buf,
                "mask": mask_buf,
            },
        )[0][0]

        vec = np.asarray(out, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        else:
            vec = np.mean(tail_embs, axis=0)
            vec /= max(float(np.linalg.norm(vec)), 1e-8)
        return vec

    def project_umap(self, vec_128: np.ndarray) -> tuple[float, float]:
        """Project a 128-d embedding to 2D UMAP coordinates in <1ms."""
        inp = np.ascontiguousarray(vec_128.reshape(1, self.emb_dim), dtype=np.float32)
        xy = self._umap_sess.run(None, {"embedding": inp})[0][0]
        return float(xy[0]), float(xy[1])
