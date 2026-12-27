from ddgs import DDGS

query = "NFL NHL NBA games tonight December 11 2026"

try:
    results = list(DDGS().text(query, max_results=5))

    print(f"Results found: {len(results)}")

    for result in results:
        print(result)
        print("-" * 50)

except Exception as e:
    print(f"Search error: {e}")