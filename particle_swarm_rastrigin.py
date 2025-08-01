import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def rastrigin(X):
    x, y = X
    return 20 + x**2 + y**2 - 10 * (np.cos(2*np.pi*x) + np.cos(2*np.pi*y))

def particle_swarm_optimization(runs=10, generations=100, pop_size=30, w=0.5, c1=1.5, c2=1.5, seed=42):
    bounds = [-5.12, 5.12]
    all_runs = []

    for run in range(runs):
        np.random.seed(seed)  # Fixed seed for identical runs
        X = np.random.uniform(bounds[0], bounds[1], (pop_size, 2))
        V = np.random.uniform(-1, 1, (pop_size, 2))
        pbest = X.copy()
        pbest_val = np.array([rastrigin(ind) for ind in X])
        gbest = X[np.argmin(pbest_val)]
        history = []

        for _ in range(generations):
            r1, r2 = np.random.rand(pop_size, 2), np.random.rand(pop_size, 2)
            V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
            X = np.clip(X + V, bounds[0], bounds[1])
            f_values = np.array([rastrigin(ind) for ind in X])
            better = f_values < pbest_val
            pbest[better] = X[better]
            pbest_val[better] = f_values[better]
            gbest = X[np.argmin(pbest_val)]
            history.append(np.min(pbest_val))

        all_runs.append(history)
        print(f"Run {run+1}: Final Best Fitness = {history[-1]:.6f}")

    avg_history = np.mean(all_runs, axis=0)
    df = pd.DataFrame({'Generation': range(1, generations + 1), 'Best_Fitness': avg_history})
    df.to_csv('pso_rastrigin.csv', index=False)

    plt.plot(df['Generation'], df['Best_Fitness'], label='PSO (Avg of Runs)')
    plt.xlabel('Generation')
    plt.ylabel('Best Fitness')
    plt.title('Particle Swarm Optimization on Rastrigin Function')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('pso_rastrigin.png', dpi=300)
    plt.show()

if __name__ == '__main__':
    particle_swarm_optimization()