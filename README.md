# IHRI Project 1: OP Deep Structure Proof of Concept

## Overview
This repository contains the codebase and analytical pipeline for the **OP Deep Structure Proof of Concept**. The primary objective of this project is to validate the protocol drift hypothesis using the MIMIC-IV-Demo dataset. 

By running an end-to-end analytical pipeline and integrating Neo4j for graph-based governance analysis, this project provides a statistical proof of protocol drift and system tipping points in organizational and clinical settings.

## Features
- **Data Integration:** Utilizes the `mimic-iv-clinical-database-demo-2.2` dataset to analyze clinical drift.
- **Analytical Pipeline:** A complete set of Python scripts located in `op_deep_structure/scripts` automating extraction, statistical validation, and reporting.
- **Neo4j Graph Database Integration:** Visualizes and queries governance analysis and node relationships representing operational structures.
- **Automated Reporting:** Generates comprehensive, professional technical PDF and HTML reports outlining statistical findings, system tipping points, and recommendations.

## Directory Structure
- `op_deep_structure/`: Core implementation module containing configurations, environments, and orchestration logic.
  - `requirements.txt`: Python dependencies.
  - `run_all.py`: Master pipeline execution script.
  - `scripts/`: Step-by-step modular pipeline scripts.
  - `data/`: Extracted and intermediate dataset storage.
  - `output/`: Generated charts, visualizations, and final analytical reports.
- `mimic-iv-clinical-database-demo-2.2/`: Source data bundle for the proof of concept.
- `OP_Deep_Structure_Report.pdf`: Final consolidated comprehensive PDF report highlighting the findings.
  
## Getting Started

### Prerequisites
- Python 3.9+
- Neo4j Desktop or Server instance
- Required libraries in `op_deep_structure/requirements.txt`

### Setup and Execution
1. Clone the repository.
2. Navigate into the core directory: `cd op_deep_structure`.
3. Create a python virtual environment and activate it.
4. Install dependencies: `pip install -r requirements.txt`.
5. Ensure Neo4j credentials and environment settings are appropriately configured in the `.env` file.
6. Run the master pipeline:
   ```bash
   python run_all.py
   ```
7. View generated outputs and reports in the `op_deep_structure/output/` directory.

## License
Refer to the associated LICENSE file within the MIMIC database for data usage terms.
