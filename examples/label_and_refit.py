"""One label-and-refit round on independent simulated sensor observations."""

import numpy as np

from blindspot import Auditor, Batch, SliceConfig
from blindspot.training import LinearHead


def run():
    rng = np.random.default_rng(31)

    def draw(n, prevalence=0.25):
        # We can observe the first sensor, the second sensor and a site indicator.
        site = rng.random(n) < prevalence
        latent = rng.normal(size=n)
        y = (latent > 0).astype(int)
        x = np.column_stack((latent + 2 * site, latent + rng.normal(size=n), site.astype(float)))
        return x, y, site

    x, y, _ = draw(100, prevalence=0.02)
    baseline = LinearHead(2).fit(x, y)

    def observations(role, features, labels=None):
        return Batch(
            [f"{role}-{i}" for i in range(len(features))],
            features,
            logits=baseline.logits(features),
            labels=labels,
        )

    training = observations("train", x, y)
    ax, ay, _ = draw(1200)
    audit = Auditor(
        dataset=observations("audit", ax, ay), config=SliceConfig(k=4, dimensions=3), seed=31
    ).run()
    px, withheld, _ = draw(300)
    pool = observations("pool", px)
    queue = audit.recommend_samples(pool, 24, anchors=training)
    # Replace this simulated oracle with actual human judgments keyed by stable ID.
    lookup = dict(zip(pool.ids, withheld, strict=True))
    returned = {item["id"]: int(lookup[item["id"]]) for item in queue}
    refit = audit.refit_head(training, returned, weighting="erm")

    tx, ty, test_site = draw(600)
    evaluation = refit.evaluate(observations("test", tx, ty), groups=test_site.astype(int))
    print("labels added", evaluation["n_queried"])
    for key in ("before", "after"):
        print(
            key,
            "accuracy",
            evaluation[key]["accuracy"],
            "worst site",
            evaluation["groups"][key]["worst"],
        )
    print("corrected", evaluation["corrected"], "regressed", evaluation["regressed"])
    return evaluation


if __name__ == "__main__":
    run()
