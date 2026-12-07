"""
Cross-process rate limiter with dynamic multi-key pool rotation using multiprocessing.Manager.

Each (api_key, model) pair maintains its own token bucket (RPM) and daily counter (RPD).
When a worker needs to make an API call for a model, limiter.acquire(model) dynamically
selects the best available key from the pool:
- Skips keys that have exhausted their daily limit (RPD) for that model.
- Picks a key with an RPM token available immediately (balanced by lowest daily usage).
- If all non-exhausted keys are waiting on RPM refill, waits for the shortest refill time.
- If ALL keys have exhausted their daily limit, sleeps until the earliest daily reset.
"""
import time
from dataclasses import dataclass
from multiprocessing.managers import SyncManager


@dataclass
class ModelLimits:
    rpm: int   # requests per minute
    rpd: int   # requests per day
    tpm: int = 0  # tokens per minute (0 = unlimited, reserved for future use)


class RateLimiter:
    """Cross-process rate limiter with dynamic multi-key pool rotation."""

    def __init__(self, manager: SyncManager, limits: dict[str, ModelLimits], api_keys: list[str]):
        """
        Args:
            manager: multiprocessing.Manager instance (must be started).
            limits: {model_name: ModelLimits} from config.
            api_keys: list of all available Gemini API keys.
        """
        self._state = manager.dict()
        self._lock = manager.Lock()
        self._limits = limits
        self._api_keys = list(api_keys)

    def acquire(self, model: str, preferred_key: str | None = None) -> str:
        """Block until an API request slot is available for `model`, and return the assigned api_key.

        Dynamically rotates across all keys, skipping any key that hit its daily limit for this model.
        """
        limits = self._get_limits(model)

        while True:
            with self._lock:
                now = time.time()

                available_keys = []
                refill_waits = []
                reset_times = []

                # If preferred_key is specified, check it first; otherwise check all keys
                keys_to_check = list(self._api_keys)
                if preferred_key and preferred_key in keys_to_check:
                    keys_to_check.remove(preferred_key)
                    keys_to_check.insert(0, preferred_key)

                for api_key in keys_to_check:
                    key_id = f"{api_key[-8:]}:{model}"
                    state = self._get_or_init(key_id, limits, now)

                    # 1. Daily limit check & reset
                    if now - state["daily_reset"] >= 86400:
                        state["daily_count"] = 0
                        state["daily_reset"] = now

                    if state["daily_count"] >= limits.rpd:
                        # Key has hit its daily limit for this specific model
                        reset_times.append(state["daily_reset"] + 86400)
                        self._state[key_id] = state
                        continue

                    # 2. Refill RPM token bucket
                    elapsed = now - state["last_refill"]
                    refill = elapsed * (limits.rpm / 60.0)
                    state["tokens"] = min(float(limits.rpm), state["tokens"] + refill)
                    state["last_refill"] = now

                    if state["tokens"] >= 1.0:
                        available_keys.append((api_key, key_id, state))
                    else:
                        wait = (1.0 - state["tokens"]) / (limits.rpm / 60.0)
                        refill_waits.append((wait, api_key, key_id, state))

                    self._state[key_id] = state

                # Case A: At least one key has tokens available right now
                if available_keys:
                    # Sort by daily_count ascending to balance usage evenly across keys
                    available_keys.sort(key=lambda item: item[2]["daily_count"])
                    chosen_key, chosen_id, chosen_state = available_keys[0]

                    chosen_state["tokens"] -= 1.0
                    chosen_state["daily_count"] += 1
                    self._state[chosen_id] = chosen_state

                    remaining_rpm = int(chosen_state["tokens"])
                    remaining_rpd = limits.rpd - chosen_state["daily_count"]
                    key_masked = f"...{chosen_key[-6:]}"
                    print(
                        f"    [RateLimit] {model}: using key {key_masked} "
                        f"(~{remaining_rpm} RPM tokens left, {remaining_rpd}/{limits.rpd} RPD remaining)"
                    )
                    return chosen_key

                # Case B: All non-exhausted keys are waiting on RPM refill
                if refill_waits:
                    refill_waits.sort(key=lambda item: item[0])
                    shortest_wait = refill_waits[0][0]
                    wait_to_sleep = min(max(0.2, shortest_wait), 10.0)
                    print(
                        f"    [RateLimit] {model}: all active keys waiting on RPM ({limits.rpm}/min). "
                        f"Waiting {wait_to_sleep:.1f}s for next slot..."
                    )
                    sleep_time = wait_to_sleep

                # Case C: ALL registered keys have exhausted their daily limit for this model
                else:
                    earliest_reset = min(reset_times) if reset_times else (now + 86400)
                    time_until_reset = max(0, earliest_reset - now)
                    sleep_time = min(time_until_reset, 60.0)
                    num_keys = len(self._api_keys)
                    print(
                        f"    [RateLimit] Daily limit ({limits.rpd} RPD) hit on ALL {num_keys} keys for {model}. "
                        f"Sleeping {time_until_reset / 60:.0f}min until reset."
                    )

            # Sleep outside the lock so other processes aren't blocked
            time.sleep(sleep_time + 0.1)

    def mark_daily_exhausted(self, api_key: str, model: str):
        """Immediately mark a key as daily exhausted (e.g. if the API returns a 429 quota error)."""
        key_id = f"{api_key[-8:]}:{model}"
        limits = self._get_limits(model)
        with self._lock:
            now = time.time()
            state = self._get_or_init(key_id, limits, now)
            state["daily_count"] = limits.rpd
            self._state[key_id] = state
            key_masked = f"...{api_key[-6:]}"
            print(f"    [RateLimit] Marked key {key_masked} as daily exhausted for {model}.")

    def _get_limits(self, model: str) -> ModelLimits:
        if model in self._limits:
            return self._limits[model]
        for pattern, lim in self._limits.items():
            if model.startswith(pattern) or pattern in model:
                return lim
        return ModelLimits(rpm=10, rpd=500)

    def _get_or_init(self, key: str, limits: ModelLimits, now: float) -> dict:
        if key not in self._state:
            self._state[key] = {
                "tokens": float(limits.rpm),
                "last_refill": now,
                "daily_count": 0,
                "daily_reset": now,
            }
        return dict(self._state[key])
