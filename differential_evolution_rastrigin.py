import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def rastrigin(X):
    x, y = X
    return 20 + x**2 + y**2 - 10 * (np.cos(2*np.pi*x) + np.cos(2*np.pi*y))

def differential_evolution(runs=10, generations=100, pop_size=30, F=0.5, CR=0.9,seed=42):
    bounds = [-5.12, 5.12]
    all_runs = []

    for run in range(runs):
        np.random.seed(seed + run)  # Same reproducibility and variation
        pop = np.random.uniform(bounds[0], bounds[1], (pop_size, 2)) # Initialize population
        history = []

        for _ in range(generations):
            new_pop = []
            for i in range(pop_size):
                # Mutation
                idxs = [idx for idx in range(pop_size) if idx != i]
                a, b, c = pop[np.random.choice(idxs, 3, replace=False)]
                mutant = np.clip(a + F * (b - c), bounds[0], bounds[1])
                # Crossover
                cross_points = np.random.rand(2) < CR
                if not np.any(cross_points):
                    cross_points[np.random.randint(0, 2)] = True
                trial = np.where(cross_points, mutant, pop[i])
                # Selection
                new_pop.append(trial if rastrigin(trial) < rastrigin(pop[i]) else pop[i])

            pop = np.array(new_pop)
            best_fitness = np.min([rastrigin(ind) for ind in pop])
            history.append(best_fitness)

        all_runs.append(history)
        print(f"Run {run+1}: Final Best Fitness = {history[-1]:.6f}")

    # Average results across runs
    avg_history = np.mean(all_runs, axis=0)
    df = pd.DataFrame({'Generation': range(1, generations + 1), 'Best_Fitness': avg_history})
    df.to_csv('de_rastrigin.csv', index=False)

    # Plot
    plt.plot(df['Generation'], df['Best_Fitness'], label='DE (Avg of Runs)')
    plt.xlabel('Generation')
    plt.ylabel('Best Fitness')
    plt.title('Differential Evolution on Rastrigin Function')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('de_rastrigin.png', dpi=300)
    plt.show()

if __name__ == '__main__':
    differential_evolution()