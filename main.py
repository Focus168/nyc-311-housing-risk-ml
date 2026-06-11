from .build_training_dataset import build_bbl_year_dataset
from .model_selection import main as model_selection_main
from .plot_results import main as plot_results_main


def main() -> None:
    build_bbl_year_dataset()
    model_selection_main()
    plot_results_main()
    print("Model selection and baseline experiments completed.")


if __name__ == "__main__":
    main()
