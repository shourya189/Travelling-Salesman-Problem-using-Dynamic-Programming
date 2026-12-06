import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ---------------------------------------------------------
# TSP USING DYNAMIC PROGRAMMING
# Visual demonstration with a step-by-step route and cost
# ---------------------------------------------------------

city_names = ["A", "B", "C", "D"]

distance = [
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0]
]

# Arrange cities in a diamond/circular layout for the animation.
locations = {
    0: (0, 2.2),
    1: (2.2, 0.7),
    2: (0, -1.2),
    3: (-2.2, 0.7)
}


def held_karp(costs):
    """Return the minimum tour cost and route using bitmask DP."""
    size = len(costs)
    states = 1 << size
    infinity = float("inf")

    # best[mask][end] = cheapest cost to reach end after visiting mask.
    best = [[infinity] * size for _ in range(states)]
    previous_city = [[None] * size for _ in range(states)]

    best[1][0] = 0

    for mask in range(states):
        if mask & 1 == 0:
            continue

        for end in range(size):
            if not (mask & (1 << end)) or best[mask][end] == infinity:
                continue

            for next_city in range(1, size):
                bit = 1 << next_city

                if mask & bit:
                    continue

                expanded_mask = mask | bit
                candidate = best[mask][end] + costs[end][next_city]

                if candidate < best[expanded_mask][next_city]:
                    best[expanded_mask][next_city] = candidate
                    previous_city[expanded_mask][next_city] = end

    all_visited = states - 1
    answer = infinity
    final_city = None

    for end in range(1, size):
        candidate = best[all_visited][end] + costs[end][0]
        if candidate < answer:
            answer = candidate
            final_city = end

    # Trace parent states backwards to recover the route.
    route_backwards = []
    mask = all_visited
    current = final_city

    while current is not None:
        route_backwards.append(current)
        parent = previous_city[mask][current]
        mask ^= 1 << current
        current = parent

    route = list(reversed(route_backwards))
    route.append(0)

    return answer, route


minimum_cost, route = held_karp(distance)

# Build information for each animated step.
steps = []
running_total = 0

for step_number in range(len(route) - 1):
    source = route[step_number]
    destination = route[step_number + 1]
    edge_cost = distance[source][destination]
    running_total += edge_cost

    steps.append({
        "source": source,
        "destination": destination,
        "edge_cost": edge_cost,
        "running_total": running_total,
        "visited": route[:step_number + 2]
    })

print("Best tour:", " -> ".join(city_names[x] for x in route))
print("Minimum cost:", minimum_cost)

# ---------------------------------------------------------
# DRAW AND ANIMATE
# ---------------------------------------------------------

fig, (map_ax, info_ax) = plt.subplots(
    1, 2,
    figsize=(10, 5),
    gridspec_kw={"width_ratios": [1.5, 1]}
)

fig.suptitle(
    "Travelling Salesman Problem | Dynamic Programming",
    fontsize=14,
    fontweight="bold"
)


def draw_frame(frame):
    map_ax.clear()
    info_ax.clear()

    map_ax.set_title("City route", fontsize=12)
    map_ax.set_xlim(-3, 3)
    map_ax.set_ylim(-2, 3)
    map_ax.set_aspect("equal")
    map_ax.axis("off")

    # Draw every possible road faintly and show its distance.
    for first in range(len(city_names)):
        for second in range(first + 1, len(city_names)):
            x1, y1 = locations[first]
            x2, y2 = locations[second]

            map_ax.plot(
                [x1, x2], [y1, y2],
                color="lightgray",
                linewidth=1.5,
                zorder=1
            )

            label_x = (x1 + x2) / 2
            label_y = (y1 + y2) / 2
            map_ax.text(
                label_x, label_y,
                str(distance[first][second]),
                fontsize=9,
                color="dimgray",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8}
            )

    # Draw all route edges completed so far.
    completed = min(frame, len(steps))

    for index in range(completed):
        item = steps[index]
        a = item["source"]
        b = item["destination"]
        x1, y1 = locations[a]
        x2, y2 = locations[b]

        map_ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "->",
                "color": "forestgreen",
                "linewidth": 3,
                "shrinkA": 18,
                "shrinkB": 18
            },
            zorder=3
        )

    # Mark each city.
    for index, name in enumerate(city_names):
        x, y = locations[index]
        map_ax.scatter(
            x, y,
            s=850,
            color="lightblue",
            edgecolor="midnightblue",
            linewidth=2,
            zorder=4
        )
        map_ax.text(
            x, y, name,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            zorder=5
        )

    # Information panel changes on every frame.
    info_ax.axis("off")
    info_ax.set_title("Journey progress", fontsize=12)

    if frame == 0:
        info_ax.text(
            0.05, 0.82,
            "Starting point: A\n\nNo road selected yet.",
            fontsize=12,
            va="top"
        )
        info_ax.text(
            0.05, 0.48,
            "The DP algorithm has\ncalculated the best tour.",
            fontsize=11,
            color="dimgray",
            va="top"
        )
    else:
        current = steps[frame - 1]
        visited_names = [
            city_names[x] for x in current["visited"]
        ]

        info_ax.text(
            0.05, 0.88,
            f"Step {frame} of {len(steps)}",
            fontsize=13,
            fontweight="bold",
            va="top"
        )
        info_ax.text(
            0.05, 0.68,
            f"Travel: {city_names[current['source']]} "
            f"to {city_names[current['destination']]}",
            fontsize=11,
            va="top"
        )
        info_ax.text(
            0.05, 0.50,
            f"Distance of this road: {current['edge_cost']}",
            fontsize=10,
            va="top"
        )
        info_ax.text(
            0.05, 0.34,
            f"Visited cities: {', '.join(visited_names)}",
            fontsize=10,
            va="top"
        )
        info_ax.text(
            0.05, 0.16,
            f"Running cost: {current['running_total']}",
            fontsize=12,
            fontweight="bold",
            color="darkgreen",
            va="top"
        )

    if frame == len(steps):
        info_ax.text(
            0.05, 0.02,
            f"FINAL MINIMUM COST: {minimum_cost}",
            fontsize=11,
            fontweight="bold",
            color="green",
            va="bottom"
        )

    fig.tight_layout(rect=[0, 0.02, 1, 0.92])


animation = FuncAnimation(
    fig,
    draw_frame,
    frames=len(steps) + 1,
    interval=1400,
    repeat=True,
    cache_frame_data=False
)

# Save to the current user's Desktop; if unavailable, use Home folder.
output_file = Path.home() / "Desktop" / "TSP_DP_Demo.gif"

try:
    animation.save(str(output_file), writer=PillowWriter(fps=1))
except (OSError, FileNotFoundError):
    output_file = Path.home() / "TSP_DP_Demo.gif"
    animation.save(str(output_file), writer=PillowWriter(fps=1))

print("Animation saved to:", output_file)
plt.show()
