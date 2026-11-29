import httpx


class EngineClientError(Exception):
    def __init__(self, field: str, message: str):
        self.field = field
        self.message = message
        super().__init__(f"{field} : {message}")


class EngineClient:
    def __init__(self, base_url="http://127.0.0.1:8000") -> None:
        self._http = httpx.Client(base_url=base_url, timeout=5.0)

    def health(self) -> dict:
        r = self._http.get("/health")
        r.raise_for_status()
        return r.json()

    def generate(self, prompt_ids: list[int], max_new_tokens: int, seed: int) -> dict:
        """POST /generate. Returns the parsed body:
        {"completion_ids": list[int], "cache_bytes": int, "tokens_per_s": float}."""
        r = self._http.post(
            "/generate",
            json={"prompt_ids": prompt_ids, "max_new_tokens": max_new_tokens, "seed": seed},
        )

        if r.status_code == 422:
            detail = r.json()["detail"]
            if isinstance(detail, list):
                # Field-constraint rejections arrive as a list of per-field
                # dicts; surface them as words instead of a list repr.
                detail = "; ".join(
                    f"{d.get('loc', ['?'])[-1]}: {d.get('msg', '')}" for d in detail
                )
            raise EngineClientError(field="generate", message=str(detail))

        r.raise_for_status()
        return r.json()

    def cache_stats(self) -> dict:
        r = self._http.get("/cache/stats")
        r.raise_for_status()
        return r.json()
