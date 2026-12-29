import json, sys, statistics as s

a, b = [json.load(open(f + ".json")) for f in sys.argv[1:]]
assert len(a) == 12 and a.keys() == b.keys()
failed = False
for key in ["local", "car-damage", "car-part", "masks"]:
    mismatches = [
        i for i in a if key not in a[i] or key not in b[i] or a[i][key] != b[i][key]
    ]
    print(key, "mismatch", mismatches)
    failed |= bool(mismatches)
for z in [a, b]:
    print(
        len(z),
        sum(len(r.get("masks", [])) for r in z.values()),
        sum(len(r["local"]["findings"]) for r in z.values() if "local" in r),
    )
    for k in ["car-part", "car-damage", "comparison"]:
        v = [r[k + "-ms"] for r in z.values() if k + "-ms" in r]
        print(k, round(s.median(v), 1), round(s.mean(v), 1), "max", max(v))
    for k in ["car-part", "car-damage"]:
        print(
            k,
            {
                stage: round(
                    s.median(
                        [
                            r[k + "-timing"][stage]
                            for r in z.values()
                            if k + "-timing" in r
                        ]
                    ),
                    1,
                )
                for stage in next(iter(z.values()))[k + "-timing"]
            },
        )

sys.exit(int(failed))
