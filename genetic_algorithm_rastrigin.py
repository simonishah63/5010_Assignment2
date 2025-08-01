import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Rastrigin function definition
def rastrigin(X):
    x, y = X
    return 20 + x**2 + y**2 - 10 * (np.cos(2*np.pi*x) + np.cos(2*np.pi*y))

# Genetic Algorithm Implementation
def genetic_algorithm(runs=10, generations=100, pop_size=30, mutation_rate=0.1, crossover_rate=0.8, seed=42):
    bounds = [-5.12, 5.12] # search space bounds
    all_runs = []

    for run in range(runs): # Repeat multiple runs for averaging
        np.random.seed(seed)  # Set same seed before each run 
        pop = np.random.uniform(bounds[0], bounds[1], (pop_size, 2)) # Initialize population
        history = []

        # Crossover and mutation
        for _ in range(generations):
            new_pop = []
            for _ in range(pop_size // 2):
                # Select 2 parents randomly
                parents = pop[np.random.choice(pop_size, 2, replace=False)]
                # Crossover
                if np.random.rand() < crossover_rate:
                    alpha = np.random.rand()
                    child1 = alpha * parents[0] + (1 - alpha) * parents[1]
                    child2 = alpha * parents[1] + (1 - alpha) * parents[0]
                else:
                    child1, child2 = np.copy(parents[0]), np.copy(parents[1])

                # Mutation
                for child in [child1, child2]:
                    if np.random.rand() < mutation_rate:
                        child += np.random.uniform(-1, 1, 2)
                    child = np.clip(child, bounds[0], bounds[1])
                    new_pop.append(np.copy(child))

            pop = np.array(new_pop)
            fitness = np.array([rastrigin(ind) for ind in pop])
            best_fitness = np.min(fitness)
            history.append(best_fitness)

        all_runs.append(history)
        print(f"Run {run+1}: Best Fitness = {history[-1]:.6f}")

    # Average across all runs
    avg_history = np.mean(all_runs, axis=0)
    df = pd.DataFrame({'Generation': range(1, generations + 1), 'Best_Fitness': avg_history})
    df.to_csv('ga_rastrigin.csv', index=False)

    # Plot
    plt.plot(df['Generation'], df['Best_Fitness'], label='GA (Avg of Runs)')
    plt.xlabel('Generation')
    plt.ylabel('Best Fitness')
    plt.title('Genetic Algorithm on Rastrigin Function')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('ga_rastrigin.png', dpi=300)
    plt.show()

if __name__ == '__main__':
    genetic_algorithm()