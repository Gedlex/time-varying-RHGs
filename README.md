# Time-Varying RHGs

![Project Image](figures/figure_receding_horizon_games.svg)

## Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/)

## Installation

1. Clone this repository or download the code as a ZIP archive and extract it to a folder of your choice.

2. From the project root, set up the environment by running

    ```bash
    uv sync
    ```

    This creates a `.venv` folder and installs the pinned Python version, together with all dependencies.

## Running the Notebooks

The repository contains two notebooks:

- `empc_DSMPC.ipynb`: demand-side management MPC (DSMPC)
- `empc_gruene.ipynb`: economic MPC without terminal ingredients (Grüne and Pirkelmann)

Start JupyterLab from the project root with

```bash
uv run jupyter lab
```

and open one of the notebooks from the file browser. In VS Code, open the notebook and select the `.venv` interpreter as the kernel.

*Note: The notebooks cannot currently be run as-is because the original test data has been removed. The data will be replaced with new test data shortly. Thank you for your understanding.*

## License

This project is licensed under the MIT License.
  
## Support and Contact

For any questions or issues related to this code, please contact the author:

- Alex Erdin: [alex.erdin@tuhh.de](mailto:alex.erdin@tuhh.de)

We appreciate any feedback, bug reports, or suggestions for improvements.
