"""Write a small synthetic ACLED-shaped Parquet dataset for local testing (no S3, no cluster).

    python synthetic.py /tmp/acled-synth
    SPARK_LOCAL=1 ACLED_DATA=/tmp/acled-synth ACLED_OUT=/tmp/acled-out python model.py

Same columns the pipeline reads, partitioned by year. Numbers are random: use it to check
that code runs and is wired correctly, never for results.
"""
import sys, random, datetime
import pandas as pd

random.seed(6000)
TYPES = ["Battles", "Explosions/Remote violence", "Violence against civilians",
         "Protests", "Riots", "Strategic developments"]
WORDS = ["clashes", "militia", "army", "protesters", "airstrike", "village", "checkpoint",
         "arrested", "killed", "displaced", "ceasefire", "rally", "police", "shelling"]


def main(out):
    rows, eid = [], 0
    for c in range(12):
        country = f"Country{c:02d}"
        first_year = random.choice([2010, 2015, 2018])
        for a in range(6):
            admin1 = f"Region{a}"
            lat, lon = random.uniform(-10, 40), random.uniform(-10, 60)
            base = random.uniform(0.2, 6)
            month = datetime.date(first_year, 1, 1)
            surge = 0
            while month <= datetime.date(2025, 9, 1):
                if random.random() < 0.04:
                    surge = random.randint(2, 5)          # escalation episode
                rate = base * (4 if surge else 1)
                surge = max(0, surge - 1)
                n = max(0, int(random.gauss(rate * 3, rate)))
                for _ in range(n):
                    eid += 1
                    t = random.choices(TYPES, weights=[3, 2, 2, 4, 1, 1])[0]
                    day = random.randint(1, 28)
                    rows.append(dict(
                        event_id_cnty=f"SYN{eid}", event_date=f"{month.year}-{month.month:02d}-{day:02d}",
                        year=month.year, time_precision=1, event_type=t, sub_event_type=t,
                        actor1=f"Actor{random.randint(1, 8)}",
                        actor2=None if random.random() < 0.5 else f"Actor{random.randint(1, 8)}",
                        civilian_targeting="Civilian targeting" if t == "Violence against civilians" else None,
                        region="Synthetic", country=country, admin1=admin1, admin2=f"{admin1}-D{random.randint(1,3)}",
                        latitude=lat + random.uniform(-0.5, 0.5), longitude=lon + random.uniform(-0.5, 0.5),
                        geo_precision=1, fatalities=int(random.expovariate(0.5)) if t in TYPES[:3] else 0,
                        notes=" ".join(random.choices(WORDS, k=random.randint(8, 30)))))
                month = (month.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)
    df = pd.DataFrame(rows)
    df.to_parquet(out, partition_cols=["year"], index=False)
    print(f"wrote {len(df):,} synthetic events to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/acled-synth")
