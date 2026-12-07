import json
from pathlib import Path

def count_unique_papers():
    results_path = Path("output/results.jsonl")
    papers_dir = Path("papers")

    if not results_path.exists():
        print(f"Error: {results_path} does not exist.")
        return

    unique_files = set()
    unique_citations = set()
    
    attack_files = set()
    defense_files = set()
    
    attack_citations = set()
    defense_citations = set()

    total_rows = 0
    attack_rows = 0
    defense_rows = 0

    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_rows += 1
            item = json.loads(line)
            paper_file = item.get("paper")
            citation = item.get("citation")
            entry_type = item.get("type")

            if paper_file:
                unique_files.add(paper_file)
            if citation:
                unique_citations.add(citation)

            if entry_type == "attack":
                attack_rows += 1
                if paper_file:
                    attack_files.add(paper_file)
                if citation:
                    attack_citations.add(citation)
            elif entry_type == "defense":
                defense_rows += 1
                if paper_file:
                    defense_files.add(paper_file)
                if citation:
                    defense_citations.add(citation)

    # Papers in papers/ folder
    all_pdfs = list(papers_dir.glob("*.pdf")) if papers_dir.exists() else []

    both_files = attack_files.intersection(defense_files)
    only_attack_files = attack_files - defense_files
    only_defense_files = defense_files - attack_files

    both_citations = attack_citations.intersection(defense_citations)

    print("=" * 60)
    print("           SLR EXTRACTION SUMMARY & PAPER COUNTS           ")
    print("=" * 60)
    print(f"Total Rows in results.jsonl:         {total_rows}")
    print(f"  - Attack Rows:                     {attack_rows}")
    print(f"  - Defense Rows:                    {defense_rows}")
    print("-" * 60)
    print(f"Unique PDF Files Processed:          {len(unique_files)}")
    print(f"  - Attack Only:                     {len(only_attack_files)}")
    print(f"  - Defense Only:                    {len(only_defense_files)}")
    print(f"  - Both Attack & Defense:           {len(both_files)}")
    print("-" * 60)
    print(f"Unique Citations Extracted:          {len(unique_citations)}")
    print(f"  - Attack Citations:                {len(attack_citations)}")
    print(f"  - Defense Citations:               {len(defense_citations)}")
    print(f"  - Both Attack & Defense Citations: {len(both_citations)}")
    print("-" * 60)
    if all_pdfs:
        print(f"Total PDFs in 'papers/' folder:      {len(all_pdfs)}")
        missing_in_results = set(p.name for p in all_pdfs) - unique_files
        print(f"PDFs in folder but not in table:     {len(missing_in_results)}")
        if missing_in_results:
            print("\nUnprocessed / Missing PDFs:")
            for p in sorted(missing_in_results):
                print(f"  - {p}")
    print("=" * 60)

if __name__ == "__main__":
    count_unique_papers()
