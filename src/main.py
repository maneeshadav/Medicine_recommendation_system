"""Command line entry point. Run 'python src/main.py all' first."""
import argparse
from pathlib import Path

import config


def main():
    parser = argparse.ArgumentParser(description="Medicine recommendation prototype")
    parser.add_argument("command", choices=["preprocess", "eda", "database", "features", "train",
                                            "evaluate", "all", "recommend", "ocr-eval"])
    parser.add_argument("args", nargs="*")
    options = parser.parse_args()

    import clustering, data_preprocessing, database, eda, evaluation, feature_extraction
    steps = {"preprocess": data_preprocessing.run, "eda": eda.run, "database": database.run,
             "features": feature_extraction.run, "train": clustering.run, "evaluate": evaluation.run}

    if options.command in steps:
        steps[options.command]()
    elif options.command == "all":
        for name, step in steps.items():
            print(f"\n=== {name} ===")
            step()
    elif options.command == "recommend":
        from recommendation import Recommender
        model = Recommender.load()
        matches = model.match(" ".join(options.args))
        if not matches:
            print("Unknown medicine. No recommendation made.")
            return
        for number, (row, score) in enumerate(matches, 1):
            print(f"{number}. {model.df.name[row]} | {model.df.composition[row]} | name match {score}")
        choice = input("Confirm the number (Enter to cancel): ").strip()
        if not (choice.isdigit() and 1 <= int(choice) <= len(matches)):
            print("Cancelled.")
            return
        results = model.recommend(matches[int(choice) - 1][0])
        for item in results:
            print(f"{item['similarity']:.3f}  {item['name']} | {item['composition']} | "
                  f"same strength: {item['same_ingredients_and_strength']}")
        if not results:
            print("No candidate passed the similarity threshold.")
        print("\n" + config.DISCLAIMER)
    else:  # ocr-eval IMAGE TRUTH.txt
        if len(options.args) != 2:
            parser.error("ocr-eval needs an image path and a text file with the correct text")
        import ocr_extraction
        lines, _, _ = ocr_extraction.extract(Path(options.args[0]).read_bytes())
        predicted = " ".join(line["text"] for line in lines)
        truth = " ".join(Path(options.args[1]).read_text().split())
        print("OCR:", predicted)
        print(f"CER: {evaluation.cer(truth, predicted):.3f}  WER: {evaluation.wer(truth, predicted):.3f}")


if __name__ == "__main__":
    main()
