"""Run only against an isolated API with disposable history and 12 validation photos."""

import argparse
import asyncio
import json
from pathlib import Path
import statistics
import time
import httpx


async def main(port, baseline, runs, check):
    assert runs > 0
    address = f"http://127.0.0.1:{int(port)}"
    ref = json.loads(Path(baseline).read_text())
    photos = sorted(Path("photos").glob("*.jpg"))
    assert len(photos) == len(ref) == 12
    files = [(p.name, p.read_bytes(), "image/jpeg") for p in photos]
    async with httpx.AsyncClient(
        base_url=address, trust_env=False, timeout=45
    ) as client:
        assert not (await client.get("/config")).json()["minio"]["enabled"]

        async def request(photo, t):
            r = await client.post("/car-damage", files={"file": photo})
            elapsed = round(1000 * (time.perf_counter() - t))
            assert r.status_code == 200, (photo[0], r.status_code, r.text[:128])
            saved = r.json()
            key = photo[0]
            assert saved["name"] == key
            for field, value in ref[key]["car-damage"].items():
                assert saved[field] == value, (key, field)
            return (
                elapsed,
                int(r.headers["x-serein-queue-ms"]),
                saved["gpu"]["peak_process_bytes"],
                saved["id"],
            )

        await request(files[0], time.perf_counter())
        singles = [
            (await request(photo, time.perf_counter()))[0] for photo in files[:4]
        ]
        print("single_ms", singles, flush=True)
        stats = []
        for i in range(runs):
            burst = (files * 2)[(4 * i) % 12 : (4 * i) % 12 + 8]
            start = time.perf_counter()
            tasks = [asyncio.create_task(request(photo, start)) for photo in burst]
            await asyncio.sleep(0.12)
            assert (await client.get("/health")).json()["ready"]
            rows = sorted(await asyncio.gather(*tasks))
            times, waits, mem, ids = zip(*rows)
            assert len(set(ids)) == len(burst)
            stats.append((times[0], times[-1], times[-1] - times[0], max(mem) // 2**20))
            print(
                "completion_ms",
                times,
                "queue_ms",
                waits,
                "first/last/spread/peak_MiB",
                stats[-1],
                flush=True,
            )
        medians = [statistics.median(x) for x in zip(*stats)]
        print("medians", medians)
        metrics = (await client.get("/metrics")).text
        print(
            *[
                line
                for line in metrics.splitlines()
                if line.startswith("serein_inference_")
            ],
            sep="\n",
        )

        if check:
            # Compare spread against elapsed time, independent of device speed.
            assert medians[2] < medians[1] / 4, "Completion times diverged"
            for name in ("admitted", "active", "queue_waiting"):
                assert f"serein_inference_{name} 0" in metrics.splitlines(), name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("runs", type=int, nargs="?", default=5)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check timing spread and queue cleanup on the new scheduler",
    )
    asyncio.run(main(**vars(parser.parse_args())))
