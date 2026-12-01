

from concurrent.futures import ThreadPoolExecutor

original = "ATGC"

variants = ["ATGC", "AAGC", "ATCC", "ATGT", "AATT"]

def evaluate_variant(variant):
    mutations = 0

    for i in range(len(original)):
        if original[i] != variant[i]:
            mutations += 1

    score = (1 - mutations / len(original)) * 100

    return variant, mutations, score

# Parallel execution
with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(evaluate_variant, variants))

# Display results
print("Variant\tMutations\tScore")

for variant, mutations, score in results:
    print(f"{variant}\t{mutations}\t\t{score:.2f}%")
