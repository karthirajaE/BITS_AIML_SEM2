"""Part 2 - finite-horizon inventory control with value and policy iteration.

Run:
    python part2_dynamic_programming.py --seed G

The script writes reproducible tables, plots, and a concise report to
``part2_results``.  Change GROUP_SEED (or use --seed) to the assigned group
seed before submission if it differs from the default.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HORIZON = 12
DISCOUNT = 1.0
VI_TOLERANCE = 1e-3
PI_EVAL_TOLERANCE = 1e-3
SIMULATIONS = 200


@dataclass(frozen=True)
class ProductData:
    name: str
    demand: np.ndarray
    unit_cost: np.ndarray
    step: int
    capacity: int
    initial_inventory: int
    max_order: int


@dataclass
class DPResult:
    values: np.ndarray
    policy: np.ndarray
    iterations: int
    sweeps: int
    final_change: float
    runtime_seconds: float


def round_nearest(value: float, step: int) -> int:
    return int(math.floor(value / step + 0.5) * step)


def prepare_data(path: Path, seed: int) -> List[ProductData]:
    """Aggregate demand/cost by product and calendar month."""
    df = pd.read_csv(path)
    required = {"ProductName", "OrderDate", "OrderItemQuantity", "PerUnitPrice"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df["OrderDate"] = pd.to_datetime(df["OrderDate"], format="%d-%b-%y", errors="coerce")
    if df["OrderDate"].isna().any():
        raise ValueError("OrderDate contains values that cannot be parsed")
    df["month"] = df["OrderDate"].dt.month

    demand = df.groupby(["ProductName", "month"])["OrderItemQuantity"].sum()
    costs = df.groupby(["ProductName", "month"])["PerUnitPrice"].mean()
    products = sorted(df["ProductName"].dropna().unique())
    random.seed(seed)
    n_products = (seed % 3) + 2
    selected = random.sample(products, n_products)

    result: List[ProductData] = []
    for product in selected:
        d = demand.get(product, pd.Series(dtype=float)).reindex(range(1, 13), fill_value=0)
        c = costs.get(product, pd.Series(dtype=float)).reindex(range(1, 13))
        product_cost_mean = float(c.mean()) if c.notna().any() else float(df["PerUnitPrice"].mean())
        c = c.fillna(product_cost_mean)
        raw_max_demand = float(d.max())
        raw_average_demand = float(d.mean())
        raw_capacity = 2 * raw_max_demand
        raw_max_order = math.ceil(0.75 * raw_average_demand)
        raw_initial = 0.5 * raw_average_demand

        # Use 10-unit discretization unless it would eliminate a positive bound.
        step = 10
        positive_bound = min(raw_capacity, raw_max_order)
        if positive_bound < step:
            step = max(1, int(math.floor(positive_bound)))
        capacity = int(math.floor(raw_capacity / step) * step)
        max_order = int(math.floor(raw_max_order / step) * step)
        if capacity <= 0 or max_order <= 0:
            step = max(1, int(math.floor(positive_bound)))
            capacity = max(step, int(math.floor(raw_capacity / step) * step))
            max_order = max(step, int(math.floor(raw_max_order / step) * step))
        initial = min(capacity, round_nearest(raw_initial, step))
        demand_grid = np.maximum(0, np.array([round_nearest(x, step) for x in d], dtype=int))
        result.append(
            ProductData(
                name=product,
                demand=demand_grid,
                unit_cost=c.to_numpy(dtype=float),
                step=step,
                capacity=capacity,
                initial_inventory=initial,
                max_order=max_order,
            )
        )
    return result


class InventoryMDP:
    """Finite-horizon inventory MDP for one product."""

    def __init__(self, data: ProductData, shortage_multiplier: float = 2.0):
        self.data = data
        self.horizon = HORIZON
        self.inventory = np.arange(0, data.capacity + data.step, data.step, dtype=int)
        self.shortage_multiplier = shortage_multiplier

    def get_valid_actions(self, state: Tuple[int, int]) -> np.ndarray:
        month, inventory = state
        if month < 0 or month >= self.horizon:
            return np.array([], dtype=int)
        max_feasible = min(self.data.max_order, self.data.capacity - inventory)
        return np.arange(0, max_feasible + self.data.step, self.data.step, dtype=int)

    def outcomes(self, month: int) -> List[Tuple[int, float]]:
        nominal = int(self.data.demand[month])
        values = [round_nearest(0.8 * nominal, self.data.step),
                  round_nearest(nominal, self.data.step),
                  round_nearest(1.2 * nominal, self.data.step)]
        probabilities = [0.2, 0.6, 0.2]
        combined: Dict[int, float] = {}
        for value, probability in zip(values, probabilities):
            combined[value] = combined.get(value, 0.0) + probability
        return sorted(combined.items())

    def transitions(self, state: Tuple[int, int], action: int) -> List[Tuple[Tuple[int, int], float, float]]:
        month, inventory = state
        if int(action) not in self.get_valid_actions(state):
            raise ValueError(f"Invalid action {action} for state {state}")
        cost_per_unit = float(self.data.unit_cost[month])
        holding = 0.05 * cost_per_unit
        shortage = self.shortage_multiplier * cost_per_unit
        transitions = []
        for demand, probability in self.outcomes(month):
            balance = inventory + action - demand
            remaining = max(0, balance)
            unmet = max(0, -balance)
            cost = cost_per_unit * action + holding * remaining + shortage * unmet
            next_inventory = min(self.data.capacity, remaining)
            next_state = (month + 1, next_inventory)
            transitions.append((next_state, probability, -cost))
        return transitions

    def reset(self, inventory: int | None = None) -> Tuple[int, int]:
        return (0, self.data.initial_inventory if inventory is None else int(inventory))

    def step(self, state: Tuple[int, int], action: int, demand: int) -> Tuple[Tuple[int, int], float, bool, Dict[str, float]]:
        month, inventory = state
        if demand not in {x[0] for x in self.outcomes(month)}:
            raise ValueError(f"Demand {demand} is not a model outcome")
        cost_per_unit = float(self.data.unit_cost[month])
        balance = inventory + action - demand
        remaining = max(0, balance)
        unmet = max(0, -balance)
        purchase_cost = cost_per_unit * action
        holding_cost = 0.05 * cost_per_unit * remaining
        shortage_cost = self.shortage_multiplier * cost_per_unit * unmet
        next_state = (month + 1, min(self.data.capacity, remaining))
        return next_state, -(purchase_cost + holding_cost + shortage_cost), month + 1 >= self.horizon, {
            "purchase": purchase_cost, "holding": holding_cost, "shortage": shortage_cost,
            "demand": float(demand), "fulfilled": float(demand - unmet), "unmet": float(unmet),
        }

    def q_value(self, values: np.ndarray, state: Tuple[int, int], action: int) -> float:
        month, inventory = state
        return sum(probability * (reward + values[next_state[0], next_state[1] // self.data.step])
                   for next_state, probability, reward in self.transitions(state, action))

    def all_q_values(self, values: np.ndarray, state: Tuple[int, int]) -> List[Tuple[int, float]]:
        return [(int(action), self.q_value(values, state, int(action)))
                for action in self.get_valid_actions(state)]


def value_iteration(env: InventoryMDP) -> DPResult:
    start = time.perf_counter()
    values = np.zeros((HORIZON + 1, len(env.inventory)), dtype=float)
    policy = np.zeros((HORIZON, len(env.inventory)), dtype=int)
    change = float("inf")
    sweeps = 0
    while change >= VI_TOLERANCE:
        new_values = values.copy()
        change = 0.0
        for month in range(HORIZON):
            for index, inventory in enumerate(env.inventory):
                q_values = env.all_q_values(values, (month, int(inventory)))
                best_action, best_value = max(q_values, key=lambda pair: (pair[1], -pair[0]))
                new_values[month, index] = best_value
                policy[month, index] = best_action
                change = max(change, abs(best_value - values[month, index]))
        values = new_values
        sweeps += 1
    for month in range(HORIZON):
        for index, inventory in enumerate(env.inventory):
            policy[month, index] = max(env.all_q_values(values, (month, int(inventory))),
                                       key=lambda pair: (pair[1], -pair[0]))[0]
    return DPResult(values, policy, sweeps, sweeps, change, time.perf_counter() - start)


def policy_iteration(env: InventoryMDP) -> DPResult:
    start = time.perf_counter()
    values = np.zeros((HORIZON + 1, len(env.inventory)), dtype=float)
    policy = np.zeros((HORIZON, len(env.inventory)), dtype=int)
    for month in range(HORIZON):
        for index, inventory in enumerate(env.inventory):
            policy[month, index] = int(env.get_valid_actions((month, int(inventory)))[0])

    improvement_iterations = 0
    evaluation_sweeps = 0
    stable = False
    while not stable:
        while True:
            new_values = values.copy()
            change = 0.0
            for month in range(HORIZON):
                for index, inventory in enumerate(env.inventory):
                    new_values[month, index] = env.q_value(values, (month, int(inventory)), policy[month, index])
                    change = max(change, abs(new_values[month, index] - values[month, index]))
            values = new_values
            evaluation_sweeps += 1
            if change < PI_EVAL_TOLERANCE:
                break

        stable = True
        improvement_iterations += 1
        for month in range(HORIZON):
            for index, inventory in enumerate(env.inventory):
                best_action = max(env.all_q_values(values, (month, int(inventory))),
                                  key=lambda pair: (pair[1], -pair[0]))[0]
                if best_action != policy[month, index]:
                    policy[month, index] = best_action
                    stable = False
    return DPResult(values, policy, improvement_iterations, evaluation_sweeps,
                    change, time.perf_counter() - start)


def simulate(env: InventoryMDP, policy: np.ndarray, random_numbers: np.ndarray) -> pd.DataFrame:
    rows = []
    for run in range(random_numbers.shape[0]):
        state = env.reset()
        for month in range(HORIZON):
            action = int(policy[month, state[1] // env.data.step])
            outcomes = env.outcomes(month)
            cumulative = 0.0
            demand = outcomes[-1][0]
            for candidate, probability in outcomes:
                cumulative += probability
                if random_numbers[run, month] <= cumulative:
                    demand = candidate
                    break
            next_state, _, _, costs = env.step(state, action, demand)
            rows.append({"run": run, "month": month + 1, "action": action, **costs})
            state = next_state
    return pd.DataFrame(rows)


def summarize_simulation(frame: pd.DataFrame) -> Dict[str, float]:
    totals = frame.groupby("run")[["purchase", "holding", "shortage", "unmet", "demand", "fulfilled"]].sum()
    return {
        "mean_purchasing_cost": float(totals["purchase"].mean()),
        "mean_holding_cost": float(totals["holding"].mean()),
        "mean_shortage_cost": float(totals["shortage"].mean()),
        "mean_total_cost": float((totals["purchase"] + totals["holding"] + totals["shortage"]).mean()),
        "mean_unmet_demand": float(totals["unmet"].mean()),
        "demand_fulfillment_pct": float(100 * totals["fulfilled"].sum() / totals["demand"].sum())
        if totals["demand"].sum() else float("nan"),
    }


def worked_examples() -> pd.DataFrame:
    """Reproduce the three transition calculations given in the assignment."""
    rows = []
    for demand, probability in [(100, 0.2), (120, 0.6), (140, 0.2)]:
        balance = 50 + 80 - demand
        remaining = max(0, balance)
        unmet = max(0, -balance)
        cost = 100 * 80 + 5 * remaining + 200 * unmet
        rows.append({"opening_inventory": 50, "order": 80, "demand": demand,
                     "probability": probability, "next_inventory": remaining,
                     "unmet": unmet, "cost": cost})
    return pd.DataFrame(rows)


def save_heatmap(values: np.ndarray, title: str, path: Path, cmap: str, formatter: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    image = ax.imshow(values.T, origin="lower", aspect="auto", cmap=cmap)
    ax.set_xlabel("Month")
    ax.set_ylabel("Opening inventory")
    ax.set_xticks(range(HORIZON), range(1, HORIZON + 1))
    fig.colorbar(image, ax=ax, format=formatter)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_report(output: Path, seed: int, products: Sequence[ProductData], records: List[dict]) -> None:
    lines = [
        "# Part 2 - Dynamic Programming",
        "",
        f"Group seed: **{seed}**. Products selected: {len(products)}. Horizon: 12 months.",
        "",
        "## MDP formulation",
        "- State: `(month, opening inventory)`, with inventory in multiples of the product step.",
        "- Action: order `x` in multiples of the step, `0 <= x <= min(Xmax, C - inventory)`.",
        "- Demand outcomes: rounded `(0.8d, d, 1.2d)` with probabilities `(0.2, 0.6, 0.2)`; duplicate outcomes are combined.",
        "- Transition: `next_inventory = max(0, inventory + x - demand)`; unmet demand is lost.",
        "- Reward is negative cost: `-(c*x + 0.05*c*remaining + 2*c*unmet)`, gamma = 1, terminal value = 0.",
        "- Missing product-month demand is filled with zero; missing monthly costs use that product's observed mean, or the global mean if no product cost exists.",
        "",
        "## Configuration and results",
        "",
    ]
    for product in products:
        lines += [
            f"### {product.name}",
            f"- Demand (months 1-12): `{product.demand.tolist()}`",
            f"- Unit cost (months 1-12): `{[round(x, 2) for x in product.unit_cost]}`",
            f"- Step={product.step}, capacity C={product.capacity}, initial inventory={product.initial_inventory}, Xmax={product.max_order}",
            "",
        ]
        product_records = [r for r in records if r["product"] == product.name]
        lines += ["| Metric | VI | PI |", "|---|---:|---:|"]
        for metric in ["bellman_update_sweeps", "execution_time_seconds", "optimal_initial_state_value",
                       "mean_total_cost", "mean_unmet_demand", "demand_fulfillment_pct"]:
            vi = next(r[metric] for r in product_records if r["algorithm"] == "VI")
            pi = next(r[metric] for r in product_records if r["algorithm"] == "PI")
            lines.append(f"| {metric} | {vi:.4f} | {pi:.4f} |")
        lines += ["", "The order and value heatmaps are saved beside this report.", ""]
    lines += [
        "## Analysis",
        "- VI and PI converge to the same optimal values up to the stated tolerance. Different actions can have the same value when their Q-values tie; the implementation breaks ties by choosing the smaller order.",
        "- PI typically uses fewer policy-improvement iterations, while VI has predictable finite-horizon convergence. Runtime depends on the number of evaluation sweeps and states.",
        "- Smaller discretization increases the number of inventory and action levels, increasing both memory and Bellman-work approximately quadratically in the reciprocal step.",
        "- Increasing shortage penalty from 2c to 5c makes shortages more expensive and therefore tends to increase orders where capacity and Xmax permit.",
        "- Shared capacity or budget couples products into a joint state/action space, producing a combinatorial state explosion (curse of dimensionality).",
        "- Dynamic programming requires known transitions and rewards so it can compute expected future values; unknown models require estimation or model-free learning.",
        "",
        "## Three hand-worked transition checks",
        "For opening inventory 50, order 80, capacity 200, purchase cost 100, holding cost 5, and shortage penalty 200:",
        "- Demand 100 (p=0.2) -> next inventory 30, unmet 0, cost 8,150.",
        "- Demand 120 (p=0.6) -> next inventory 10, unmet 0, cost 8,050.",
        "- Demand 140 (p=0.2) -> next inventory 0, unmet 10, cost 10,000.",
        "The expected immediate reward is `-8,460`, matching the PDF example.",
    ]
    (output / "part2_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="assigned group seed G; defaults to 42 when not provided",
    )
    parser.add_argument("--dataset", type=Path, default=Path("InventoryDataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("part2_results"))
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output.mkdir(exist_ok=True)

    products = prepare_data(args.dataset, args.seed)
    examples = worked_examples()
    expected_reward = -float((examples["probability"] * examples["cost"]).sum())
    if not math.isclose(expected_reward, -8460.0):
        raise AssertionError(f"Worked example check failed: {expected_reward}")
    examples.to_csv(args.output / "worked_examples.csv", index=False)
    records: List[dict] = []
    all_configs = []
    for product in products:
        env = InventoryMDP(product)
        vi = value_iteration(env)
        pi = policy_iteration(env)
        random_numbers = np.random.random((SIMULATIONS, HORIZON))
        vi_summary = summarize_simulation(simulate(env, vi.policy, random_numbers))
        pi_summary = summarize_simulation(simulate(env, pi.policy, random_numbers))
        initial_index = product.initial_inventory // product.step
        for algorithm, result, summary in [("VI", vi, vi_summary), ("PI", pi, pi_summary)]:
            record = {
                "product": product.name, "algorithm": algorithm,
                "bellman_update_sweeps": result.sweeps,
                "improvement_iterations": result.iterations if algorithm == "PI" else None,
                "evaluation_sweeps": result.sweeps if algorithm == "PI" else None,
                "execution_time_seconds": result.runtime_seconds,
                "optimal_initial_state_value": float(result.values[0, initial_index]),
                **summary,
            }
            records.append(record)
            pd.DataFrame(result.values[:-1], index=range(1, 13), columns=env.inventory).to_csv(
                args.output / f"{algorithm}_{product.name[:30]}_values.csv")
            pd.DataFrame(result.policy, index=range(1, 13), columns=env.inventory).to_csv(
                args.output / f"{algorithm}_{product.name[:30]}_policy.csv")
        save_heatmap(vi.policy, f"{product.name} - VI optimal order", args.output / f"{product.name[:30]}_vi_order.png", "viridis", "%d")
        save_heatmap(vi.values[:-1], f"{product.name} - VI state value", args.output / f"{product.name[:30]}_vi_value.png", "coolwarm", "%.0f")
        save_heatmap(pi.policy, f"{product.name} - PI optimal order", args.output / f"{product.name[:30]}_pi_order.png", "viridis", "%d")
        save_heatmap(pi.values[:-1], f"{product.name} - PI state value", args.output / f"{product.name[:30]}_pi_value.png", "coolwarm", "%.0f")
        all_configs.append({"product": product.name, "demand": product.demand.tolist(),
                            "unit_cost": product.unit_cost.tolist(), "step": product.step,
                            "capacity": product.capacity, "initial_inventory": product.initial_inventory,
                            "max_order": product.max_order})

        # Required sensitivity: 5x purchase cost shortage penalty for the first selected product.
        if product is products[0]:
            sensitive_env = InventoryMDP(product, shortage_multiplier=5.0)
            sensitive = value_iteration(sensitive_env)
            pd.DataFrame(sensitive.policy, index=range(1, 13), columns=sensitive_env.inventory).to_csv(
                args.output / f"{product.name[:30]}_vi_policy_shortage_5x.csv")

    pd.DataFrame(records).to_csv(args.output / "comparison.csv", index=False)
    (args.output / "configuration.json").write_text(json.dumps({"seed": args.seed, "products": all_configs}, indent=2), encoding="utf-8")
    write_report(args.output, args.seed, products, records)
    print(f"Wrote {len(records)} algorithm results to {args.output.resolve()}")
    print(pd.DataFrame(records)[["product", "algorithm", "optimal_initial_state_value", "mean_total_cost"]].to_string(index=False))


if __name__ == "__main__":
    main()
