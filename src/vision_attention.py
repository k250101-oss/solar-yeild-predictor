import base64
import hashlib
from typing import Any

import cv2
import numpy as np


class SolarHeatmapProcessor:
    def __init__(self, tile_size: tuple[int, int] = (64, 64)) -> None:
        self.tile_size = tile_size

    def build_batch(self, month_year_values: list[list[float]], years: list[int]) -> dict[str, Any]:
        matrix = np.asarray(month_year_values, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError("Month-year matrix must be a non-empty 2D array.")

        v_min = float(matrix.min())
        v_max = float(matrix.max())
        denom = max(v_max - v_min, 1e-6)
        norm_u8 = np.clip(((matrix - v_min) / denom) * 255.0, 0, 255).astype(np.uint8)

        full_upscaled = cv2.resize(norm_u8, (720, 300), interpolation=cv2.INTER_NEAREST)
        full_color = cv2.applyColorMap(full_upscaled, cv2.COLORMAP_TURBO)

        cropped_full = full_color[20:280, 40:680]
        resized_full = cv2.resize(cropped_full, (360, 150), interpolation=cv2.INTER_AREA)

        tiles: list[np.ndarray] = []
        preview_tiles: list[dict[str, Any]] = []
        w, h = self.tile_size

        for idx, year in enumerate(years):
            row_strip = norm_u8[idx : idx + 1, :]
            expanded = cv2.resize(row_strip, (144, 48), interpolation=cv2.INTER_NEAREST)
            colored = cv2.applyColorMap(expanded, cv2.COLORMAP_TURBO)
            cropped = colored[4:44, 8:136]
            resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            normalized = rgb.astype(np.float32) / 255.0
            tiles.append(normalized)
            preview_tiles.append(
                {
                    "year": int(year),
                    "mean_intensity": round(float(normalized.mean()), 4),
                    "image_base64": self._encode_png_base64(resized),
                }
            )

        batch = np.stack(tiles, axis=0)

        return {
            "batch_array": batch,
            "batch_shape": list(batch.shape),
            "batch_dtype": str(batch.dtype),
            "value_range": [round(float(batch.min()), 4), round(float(batch.max()), 4)],
            "radiation_range_mj": [round(v_min, 2), round(v_max, 2)],
            "full_heatmap_base64": self._encode_png_base64(full_color),
            "processed_crop_base64": self._encode_png_base64(resized_full),
            "year_tiles": preview_tiles,
        }

    @staticmethod
    def _encode_png_base64(bgr_image: np.ndarray) -> str:
        success, buffer = cv2.imencode(".png", bgr_image)
        if not success:
            raise RuntimeError("Failed to encode OpenCV image to PNG.")
        encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"


class SelfAttentionDemo:
    def __init__(self, d_model: int = 16, d_k: int = 8, seed: int = 42) -> None:
        self.d_model = d_model
        self.d_k = d_k
        rng = np.random.default_rng(seed)
        self.W_q = rng.normal(0.0, 0.4, size=(d_model, d_k))
        self.W_k = rng.normal(0.0, 0.4, size=(d_model, d_k))
        self.W_v = rng.normal(0.0, 0.4, size=(d_model, d_k))

    def compute(self, sentence: str) -> dict[str, Any]:
        tokens = [tok for tok in sentence.strip().split() if tok]
        if not tokens:
            raise ValueError("Input sentence must contain at least one token.")
        tokens = tokens[:14]

        embeddings = self._embed_tokens(tokens)
        Q = embeddings @ self.W_q
        K = embeddings @ self.W_k
        V = embeddings @ self.W_v

        scaled_scores = (Q @ K.T) / np.sqrt(float(self.d_k))
        weights = self._softmax(scaled_scores)
        attended = weights @ V

        return {
            "tokens": tokens,
            "num_tokens": len(tokens),
            "d_model": self.d_model,
            "d_k": self.d_k,
            "attention_weights": np.round(weights, 4).tolist(),
            "output_norms": [round(float(n), 4) for n in np.linalg.norm(attended, axis=1)],
            "architecture_notes": [
                "Input tokens are mapped to dense embeddings with positional encoding before projection into Query (Q), Key (K), and Value (V) matrices.",
                "Encoder layers apply bidirectional self-attention: Softmax(Q K^T / sqrt(d_k)) V so every token attends to all context tokens.",
                "Decoder layers apply masked self-attention to preserve causal ordering, followed by cross-attention over the encoder representations.",
            ],
        }

    def _embed_tokens(self, tokens: list[str]) -> np.ndarray:
        vecs: list[np.ndarray] = []
        for pos, token in enumerate(tokens):
            digest = hashlib.sha256(token.lower().encode("utf-8")).digest()
            token_seed = int.from_bytes(digest[:4], "little")
            tok_rng = np.random.default_rng(token_seed)
            base = tok_rng.normal(0.0, 1.0, size=self.d_model)
            pos_enc = np.array(
                [
                    np.sin(pos / (10000.0 ** (2 * (i // 2) / self.d_model)))
                    if i % 2 == 0
                    else np.cos(pos / (10000.0 ** (2 * (i // 2) / self.d_model)))
                    for i in range(self.d_model)
                ],
                dtype=float,
            )
            vecs.append(base + 0.25 * pos_enc)
        return np.vstack(vecs)

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        shifted = x - np.max(x, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)
