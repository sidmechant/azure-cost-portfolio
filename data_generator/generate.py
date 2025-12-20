import os
import uuid
import yaml
import numpy as np
import pandas as pd
from datetime import date, timedelta


# ----------------------------
# Stable namespaces (deterministic UUIDs)
# ----------------------------
# These namespaces are fixed constants: keep them unchanged to preserve ID stability across runs.
SUB_NAMESPACE = uuid.UUID("11111111-1111-1111-1111-111111111111")
RES_NAMESPACE = uuid.UUID("22222222-2222-2222-2222-222222222222")


# ----------------------------
# Helpers
# ----------------------------
def wchoice(rng, items, weights, size=None):
    w = np.array(weights, dtype=float)
    w = w / w.sum()
    return rng.choice(items, size=size, p=w)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def azure_like_resource_id(sub_id: str, rg: str, provider: str, rtype: str, name: str) -> str:
    return f"/subscriptions/{sub_id}/resourceGroups/{rg}/providers/{provider}/{rtype}/{name}"


# ----------------------------
# Catalogs (MVP)
# ----------------------------
METER_CATALOG = {
    "Virtual Machines": [
        {"MeterName": "D2s v5", "UsageUnit": "Hours", "ListUnitPrice": 0.11},
        {"MeterName": "D4s v5", "UsageUnit": "Hours", "ListUnitPrice": 0.22},
        {"MeterName": "E4s v5", "UsageUnit": "Hours", "ListUnitPrice": 0.26},
    ],
    "Azure SQL Database": [
        {"MeterName": "DTU S2", "UsageUnit": "DTU-hours", "ListUnitPrice": 0.18},
        {"MeterName": "DTU S3", "UsageUnit": "DTU-hours", "ListUnitPrice": 0.32},
    ],
    "Storage": [
        {"MeterName": "Hot LRS", "UsageUnit": "GB-day", "ListUnitPrice": 0.0012},
        {"MeterName": "Cool LRS", "UsageUnit": "GB-day", "ListUnitPrice": 0.0007},
    ],
    "App Service": [
        {"MeterName": "P1v3", "UsageUnit": "Hours", "ListUnitPrice": 0.21},
        {"MeterName": "P2v3", "UsageUnit": "Hours", "ListUnitPrice": 0.42},
    ],
    "Network": [
        {"MeterName": "Data Transfer Out", "UsageUnit": "GB", "ListUnitPrice": 0.05},
    ],
    "Other": [
        {"MeterName": "Misc", "UsageUnit": "Units", "ListUnitPrice": 0.02},
    ],
}

RESOURCE_TYPE_BY_SERVICE = {
    "Virtual Machines": ("Microsoft.Compute", "virtualMachines"),
    "Azure SQL Database": ("Microsoft.Sql", "servers/databases"),
    "Storage": ("Microsoft.Storage", "storageAccounts"),
    "App Service": ("Microsoft.Web", "sites"),
    "Network": ("Microsoft.Network", "publicIPAddresses"),
    "Other": ("Microsoft.Resources", "genericResources"),
}


# ----------------------------
# Deterministic ID builders
# ----------------------------
def stable_subscription_id(subscription_name: str) -> str:
    """
    Deterministic: same name -> same UUID across runs.
    """
    return str(uuid.uuid5(SUB_NAMESPACE, subscription_name))


def stable_resource_uid(subscription_id: str, resource_group: str, provider: str, rtype: str, resource_name: str) -> str:
    """
    Deterministic UID for the resource (not the Azure-like ResourceId).
    Useful as a stable surrogate key if needed later.
    """
    key = f"{subscription_id}|{resource_group}|{provider}|{rtype}|{resource_name}"
    return str(uuid.uuid5(RES_NAMESPACE, key))


# ----------------------------
# Generation
# ----------------------------
def main():
    # Load config (in same folder)
    with open("config.yml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rng = np.random.default_rng(int(cfg["seed"]))
    days = int(cfg["days"])

    end = date.today()
    start = end - timedelta(days=days - 1)
    date_range = pd.date_range(start=start, end=end, freq="D")

    # Output root is ../output/bronze relative to data_generator/
    out_root = os.path.normpath(os.path.join("..", "output", "bronze"))
    ensure_dir(out_root)

    # ---- dim_subscription (STABLE IDs)
    subs = cfg["subscriptions"]
    dim_subscription = pd.DataFrame({
        "SubscriptionName": [s["name"] for s in subs],
        "SubscriptionId": [stable_subscription_id(s["name"]) for s in subs],
        "SpendWeight": [float(s["weight"]) for s in subs],
    })

    # ---- dim_resource
    regions = cfg["regions"]
    region_names = [r["name"] for r in regions]
    region_weights = [r["weight"] for r in regions]

    services = cfg["services"]
    service_names = [s["name"] for s in services]
    service_weights = [s["weight"] for s in services]

    n_per_sub = int(cfg["resources_per_subscription"])

    resources_rows = []
    for _, sub in dim_subscription.iterrows():
        sub_id = sub["SubscriptionId"]
        sub_name = sub["SubscriptionName"]

        rg_choices = [
            f"rg-{sub_name.lower().replace('sub-','')}-core",
            f"rg-{sub_name.lower().replace('sub-','')}-apps",
            f"rg-{sub_name.lower().replace('sub-','')}-data",
        ]

        r_services = wchoice(rng, service_names, service_weights, size=n_per_sub)
        r_regions = wchoice(rng, region_names, region_weights, size=n_per_sub)
        rgs = wchoice(rng, rg_choices, [0.45, 0.35, 0.20], size=n_per_sub)

        created_offsets = rng.integers(low=0, high=days, size=n_per_sub)

        for i in range(n_per_sub):
            svc = str(r_services[i])
            region = str(r_regions[i])
            rg = str(rgs[i])

            provider, rtype = RESOURCE_TYPE_BY_SERVICE[svc]
            prefix = {
                "Virtual Machines": "vm",
                "Azure SQL Database": "sqldb",
                "Storage": "st",
                "App Service": "app",
                "Network": "net",
                "Other": "res",
            }[svc]

            # ResourceName deterministic (based on index i + subscription)
            res_name = f"{prefix}-{sub_name.lower().replace('sub-','')}-{i:03d}"

            # Azure-like ResourceId becomes stable because sub_id is stable and res_name is deterministic
            res_id = azure_like_resource_id(sub_id, rg, provider, rtype, res_name)

            # Optional stable surrogate key (handy later)
            res_uid = stable_resource_uid(sub_id, rg, provider, rtype, res_name)

            resources_rows.append({
                "ResourceUid": res_uid,  # stable surrogate key
                "ResourceId": res_id,    # stable across runs if config stays the same
                "ResourceName": res_name,
                "ResourceGroupName": rg,
                "SubscriptionId": sub_id,
                "SubscriptionName": sub_name,
                "ServiceName": svc,
                "ResourceType": f"{provider}/{rtype}",
                "Region": region,
                "CreatedDate": (start + timedelta(days=int(created_offsets[i]))).isoformat()
            })

    dim_resource = pd.DataFrame(resources_rows)

    # ---- bridge_resource_tag
    tags_cfg = cfg["tags"]
    env_vals, env_w = tags_cfg["env"]["values"], tags_cfg["env"]["weights"]
    cc_vals, cc_w = tags_cfg["costcenter"]["values"], tags_cfg["costcenter"]["weights"]
    app_vals, app_w = tags_cfg["app"]["values"], tags_cfg["app"]["weights"]

    owners = [f"owner_{i:02d}" for i in range(1, 16)]
    owner_w = np.ones(len(owners)) / len(owners)

    miss_cc_rate = float(cfg["tag_missing_rate"]["CostCenter"])

    bridge_rows = []
    for _, r in dim_resource.iterrows():
        rid = r["ResourceId"]
        env = wchoice(rng, env_vals, env_w)
        app = wchoice(rng, app_vals, app_w)
        owner = wchoice(rng, owners, owner_w)

        cc = None if rng.random() < miss_cc_rate else wchoice(rng, cc_vals, cc_w)

        bridge_rows.extend([
            {"ResourceId": rid, "TagKey": "Env", "TagValue": str(env)},
            {"ResourceId": rid, "TagKey": "App", "TagValue": str(app)},
            {"ResourceId": rid, "TagKey": "Owner", "TagValue": str(owner)},
        ])
        if cc is not None:
            bridge_rows.append({"ResourceId": rid, "TagKey": "CostCenter", "TagValue": str(cc)})

    bridge_resource_tag = pd.DataFrame(bridge_rows)

    # ---- fact_cost_usage_daily
    currency = str(cfg["pricing"]["currency"])
    an_rate = float(cfg["anomalies"]["rate"])
    spike_min, spike_max = cfg["anomalies"]["spike_multiplier_range"]
    drop_min, drop_max = cfg["anomalies"]["drop_multiplier_range"]

    reserved_share_prod = float(cfg["pricing"]["reserved_share_prod"])
    savings_share_prod = float(cfg["pricing"]["savingsplan_share_prod"])
    nonprod_savings_share = float(cfg["pricing"]["nonprod_savings_share"])
    rdisc_min, rdisc_max = cfg["pricing"]["reserved_discount_range"]
    sdisc_min, sdisc_max = cfg["pricing"]["savings_discount_range"]

    # lookup Env by ResourceId (for usage pattern)
    env_map = (
        bridge_resource_tag[bridge_resource_tag["TagKey"] == "Env"]
        .set_index("ResourceId")["TagValue"]
        .to_dict()
    )

    facts = []
    for d in date_range:
        d_iso = d.date().isoformat()
        is_weekend = d.dayofweek >= 5

        active = dim_resource[pd.to_datetime(dim_resource["CreatedDate"]) <= d]

        for _, res in active.iterrows():
            svc = res["ServiceName"]
            rid = res["ResourceId"]
            sub_name = res["SubscriptionName"]
            region = res["Region"]
            rg = res["ResourceGroupName"]

            meter = rng.choice(METER_CATALOG[svc])
            meter_name = meter["MeterName"]
            unit = meter["UsageUnit"]
            list_unit_price = float(meter["ListUnitPrice"])

            env = env_map.get(rid, "DEV")

            # Usage patterns
            if svc in ["Virtual Machines", "App Service"]:
                if env == "PROD":
                    usage_qty = 24.0 if rng.random() < 0.85 else float(rng.uniform(18, 24))
                else:
                    base = float(rng.uniform(8, 18))
                    usage_qty = base * (0.6 if is_weekend else 1.0)
            elif svc == "Azure SQL Database":
                usage_qty = 24.0
            elif svc == "Storage":
                usage_qty = float(rng.uniform(50, 500))  # GB-day
            elif svc == "Network":
                usage_qty = float(rng.uniform(5, 200)) * (0.7 if is_weekend else 1.0)
            else:
                usage_qty = float(rng.uniform(1, 50))

            # Pricing model & discounts
            pricing_model = "OnDemand"
            discount = 0.0
            if env == "PROD":
                r = rng.random()
                if r < reserved_share_prod:
                    pricing_model = "Reserved"
                    discount = float(rng.uniform(rdisc_min, rdisc_max))
                elif r < reserved_share_prod + savings_share_prod:
                    pricing_model = "SavingsPlan"
                    discount = float(rng.uniform(sdisc_min, sdisc_max))
            else:
                if rng.random() < nonprod_savings_share:
                    pricing_model = "SavingsPlan"
                    discount = float(rng.uniform(sdisc_min, sdisc_max))

            effective_unit_price = list_unit_price * (1.0 - discount)

            list_cost = usage_qty * list_unit_price
            eff_cost = usage_qty * effective_unit_price

            # Anomaly injection
            is_an = 0
            an_type = None
            if rng.random() < an_rate:
                is_an = 1
                an_type = str(rng.choice(["Spike", "Drop"]))
                if an_type == "Spike":
                    mult = float(rng.uniform(float(spike_min), float(spike_max)))
                    eff_cost *= mult
                    list_cost *= mult
                else:
                    mult = float(rng.uniform(float(drop_min), float(drop_max)))
                    eff_cost *= mult
                    list_cost *= mult

            facts.append({
                "Date": d_iso,
                "SubscriptionId": res["SubscriptionId"],
                "SubscriptionName": sub_name,
                "ResourceGroupName": rg,
                "ResourceId": rid,
                "ResourceUid": res["ResourceUid"],  # stable surrogate key
                "ResourceName": res["ResourceName"],
                "ServiceName": svc,
                "MeterName": meter_name,
                "Region": region,
                "UsageQuantity": round(float(usage_qty), 4),
                "UsageUnit": unit,
                "ListUnitPrice": round(float(list_unit_price), 6),
                "EffectiveUnitPrice": round(float(effective_unit_price), 6),
                "ListCost": round(float(list_cost), 2),
                "EffectiveCost": round(float(eff_cost), 2),
                "Currency": currency,
                "PricingModel": pricing_model,
                "ChargeCategory": "Usage",
                "IsAnomalyInjected": is_an,
                "AnomalyTypeInjected": an_type,
            })

    fact_cost_usage_daily = pd.DataFrame(facts)

    # ---- Output (Bronze)
    run_partition_dir = os.path.join(out_root, "run_date=" + end.isoformat())
    ensure_dir(run_partition_dir)

    dim_subscription.to_parquet(os.path.join(out_root, "dim_subscription.parquet"), index=False)
    dim_resource.to_parquet(os.path.join(out_root, "dim_resource.parquet"), index=False)
    bridge_resource_tag.to_parquet(os.path.join(out_root, "bridge_resource_tag.parquet"), index=False)
    fact_cost_usage_daily.to_parquet(os.path.join(run_partition_dir, "fact_cost_usage_daily.parquet"), index=False)

    dim_subscription.to_csv(os.path.join(out_root, "dim_subscription.csv"), index=False)
    dim_resource.to_csv(os.path.join(out_root, "dim_resource.csv"), index=False)
    bridge_resource_tag.to_csv(os.path.join(out_root, "bridge_resource_tag.csv"), index=False)
    fact_cost_usage_daily.to_csv(os.path.join(run_partition_dir, "fact_cost_usage_daily.csv"), index=False)

    # Quality checks
    assert (fact_cost_usage_daily["EffectiveCost"] >= 0).all()
    assert (fact_cost_usage_daily["ListCost"] >= fact_cost_usage_daily["EffectiveCost"]).all()

    print("✅ Generation complete (stable IDs enabled)")
    print(f"Period: {start.isoformat()} → {end.isoformat()} ({days} days)")
    print(f"Out root: {out_root}")
    print(f"Fact partition: {run_partition_dir}")
    print(f"Rows fact: {len(fact_cost_usage_daily):,}")

    # Quick sanity: show stable subscription IDs
    print("\nStable Subscription IDs:")
    print(dim_subscription[["SubscriptionName", "SubscriptionId"]].to_string(index=False))


if __name__ == "__main__":
    main()
