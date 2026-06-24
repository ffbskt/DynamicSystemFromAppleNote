from itertools import chain, combinations




# def eval(subset, agents):
#     """ Placeholder for the evaluation function.
#         It should return a score or result that quantifies the quality of the subset.
#     """
#     # Example evaluation logic (to be replaced with actual logic)
#     return sum(agent * len(subset) for agent in agents)


def find_best_subset(patterns, agent_generator, eval, kwargs):
    """ Find the best subset of patterns based on the evaluation with agents. """
    best_score = float('-inf')
    best_subset = None
    subset_results = []

    # Generate all possible subsets of patterns
    for subset in all_subsets(patterns):
        agent_table = agent_generator(kwargs['agent_class'], n=kwargs['n'], mem_size=2)
        # Evaluate the current subset
        score = eval(agent_table, kwargs['train'], kwargs['test'], patterns=subset)
        subset_results.append((subset, score))

        # Check if the current subset has a better score than the current best
        if score > best_score:
            best_score = score
            best_subset = subset

    return best_subset, subset_results


# Example usage
# patterns = ('A', 'B', 'C', 'D')
# agents = [1, 2, 3]  # Example agents, replace with actual data or logic
# best_subset, results = find_best_subset(patterns, agents)
# print("Best Subset:", best_subset)
# print("Results:", results)