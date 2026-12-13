# Deep Reinforcement Learning Lab Assignment 1 — Group 183

The repository contains two separate reports, notebooks, modular implementations, command-line runners, and generated results. Configuration: `random.seed(183)`, `numpy.random.seed(183)`, MAB amount-cluster count `L=3`, and DP product count `n=2`.

## Environment

Python 3.10 or newer is recommended. Create a virtual environment and install pinned requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

```bash
python run_mab.py --data "/Users/soulicious/Downloads/fraudDataset.csv" --group 183 --runs 5 --rounds 50000 --output-dir outputs/mab
python run_dp.py --data "/Users/soulicious/Downloads/InventoryDataset.csv" --group 183 --trajectories 100 --output-dir outputs/dp
```

Change paths to match your system. Scripts never modify or copy either original CSV. MAB reads only `amt`, `category`, and `is_fraud`, and emits only the five approved safe fields. DP maps `ProductName` to Product, `OrderItemQuantity` to Quantity Ordered, `PerUnitPrice` to Cost per Unit, and validates `OrderDate` using `%d-%b-%y` before aggregation.

## Notebooks

Install Jupyter if needed with `python -m pip install jupyter`. Open `notebooks/Team_183_MAB.ipynb` and `notebooks/Team_183_DP.ipynb` in Jupyter, edit `data_path`, and run all cells. They import the same modules as the CLI. The first code cell prints the actual runtime timestamp and the VM ID if Prayogshala provides it in `VM_ID` or `VIRTUAL_MACHINE_ID`; it does not invent an identifier. If the lab uses another variable name, update that lookup from the lab documentation and record the real VM ID before submitting.

## Outputs

- `outputs/mab/`: privacy-safe rows, arm counts/probabilities, run configuration, comparison table, and mean curves.
- `outputs/dp/`: selected monthly data, value functions and policies, VI/PI comparison and run configuration.
- `Team 183 - MAB.pdf` and `Team 183 - DP.pdf`: separate assignment reports.
- PNG figures are produced by `src/plots.py` using Pillow.

## Taxila Prayogshala proof

The assignment proof screenshots are stored in the parent assignment folder:

- [Team 183 — Dynamic Programming proof](../Taxila%20Prayogshala%20proof/Team%20183%20-%20DP.png)
- [Team 183 — Multi-Armed Bandit proof](../Taxila%20Prayogshala%20proof/Team%20183%20-%20MAB.md.png)

The assignment requires genuine timestamped screenshots and the actual VM ID from Prayogshala. Local execution is not a substitute. Run the notebooks in the authorized virtual lab, capture the notebook output and required screenshots, and include them with the submission. No virtual-lab execution is represented as completed here.

## Troubleshooting

- Missing input fields produce a clear validation error instead of silent guessing.
- Inventory dates must parse as day-abbreviated-month-two-digit-year (for example `17-Nov-16`).
- Install requirements in the active virtual environment if a dependency import fails.
- Do not add identifiers to processed MAB data or change the original inputs.

## Rebuild the reports

After both CLI analyses have completed, rebuild the separate PDFs from the generated results:

```bash
python make_reports.py --inventory-data "/path/to/InventoryDataset.csv" --output-dir .
```

`make_reports.py` writes the two PDFs to `--output-dir` and includes the source modules in code appendices. Its input paths and output directory are command-line arguments.
