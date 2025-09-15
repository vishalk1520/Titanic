from src.load_data import load_data
from src.clean_data import clean_data
from src.explore_data import explore_data
from src.stat_tests import run_tests
from src.model_build import build_model


def main():
df = load_data()
df = clean_data(df)
explore_data(df)
run_tests(df)
build_model(df)


if __name__ == "__main__":
main()