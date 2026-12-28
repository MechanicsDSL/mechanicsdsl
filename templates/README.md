# MechanicsDSL Project Templates

Starter templates for new projects using MechanicsDSL.

## Available Templates

### `basic/`
Simple starter for learning MechanicsDSL.
- Single DSL file
- Basic simulation script

## Usage

```bash
# Copy a template to start a new project
cp -r templates/basic/ my-new-project/
cd my-new-project

# Initialize
pip install mechanicsdsl-core
python simulate.py
```

## Template Structure

Each template includes:
- `mechanicsdsl.json` — Project configuration
- `*.mdsl` — Example DSL files
- `simulate.py` — Basic simulation script
