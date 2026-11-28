import os
import json
import csv
import glob
import logging
from Bio import PDB
from Bio.SeqUtils import seq1
from Bio.PDB import MMCIFParser

# --- Configuration ---
# Set up basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Define the base directory to search within.
BASE_DIR = "/home/junyu/project/sym/motif_sym/paper_design/c"

# Define the pattern to find all relevant JSON files.
SEARCH_PATTERN = os.path.join(BASE_DIR, "c*", "result", "*", "*summary_confidences_0.json")

# Define the output CSV file name.
OUTPUT_CSV_FILE = "confidence_summary_with_sequences.csv"

def extract_sequence_from_cif(cif_path):
    """
    Extract monomer sequence from CIF file containing multimeric protein
    Returns the sequence of the first chain as monomer representative
    """
    try:
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure('protein', cif_path)
        
        # Get the first chain as monomer representative
        for model in structure:
            for chain in model:
                sequence = ''
                for residue in chain:
                    if PDB.is_aa(residue):
                        sequence += seq1(residue.resname)
                
                # Return the first valid chain sequence as monomer
                if sequence:
                    return sequence
        
        return None
    except Exception as e:
        logging.error(f"Error processing CIF file {cif_path}: {e}")
        return None

def find_model_0_cif_files(folder_path):
    """
    Find all CIF files ending with _model_0.cif in the given folder
    """
    cif_pattern = os.path.join(folder_path, "*_model_0.cif")
    return glob.glob(cif_pattern)

def main():
    """
    Main function to find JSON files, extract data, find corresponding CIF files,
    extract sequences, and write everything to a CSV.
    """
    logging.info(f"Starting search in: {BASE_DIR}")
    
    # Find all files matching the pattern
    json_files = glob.glob(SEARCH_PATTERN)
    
    if not json_files:
        logging.warning("No 'summary_confidences_0.json' files found.")
        logging.warning(f"Please check if the path and pattern are correct: {SEARCH_PATTERN}")
        return

    logging.info(f"Found {len(json_files)} JSON files to process.")
    
    # A list to hold all the data we extract
    results_data = []

    # Process each file
    for file_path in json_files:
        try:
            # Extract the required folder names from the path
            path_parts = file_path.split(os.sep)
            
            # Expected structure: /.../c/c_folder/result/design_folder/summary.json
            # c_folder is at index -4, design_folder is at index -2
            c_folder_name = path_parts[-4]
            design_folder_name = path_parts[-2]
            
            # Get the folder containing the JSON file
            json_folder = os.path.dirname(file_path)

            # Read the JSON file content
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Extract ptm and iptm values
            ptm_value = data.get('ptm', 'N/A')
            iptm_value = data.get('iptm', 'N/A')
            
            # Find CIF files ending with _model_0.cif in the same folder
            cif_files = find_model_0_cif_files(json_folder)
            
            if cif_files:
                logging.info(f"Found {len(cif_files)} CIF files in {json_folder}")
                
                # Process each CIF file
                for cif_file in cif_files:
                    cif_filename = os.path.basename(cif_file)
                    sequence = extract_sequence_from_cif(cif_file)
                    
                    # Append the extracted information to our results list
                    results_data.append({
                        'c_folder': c_folder_name,
                        'design_folder': design_folder_name,
                        'ptm': ptm_value,
                        'iptm': iptm_value,
                        'cif_filename': cif_filename,
                        'sequence': sequence if sequence else 'N/A',
                        'sequence_length': len(sequence) if sequence else 0,
                        'cif_path': cif_file
                    })
            else:
                # No CIF files found, still record the JSON data
                logging.warning(f"No CIF files ending with _model_0.cif found in {json_folder}")
                results_data.append({
                    'c_folder': c_folder_name,
                    'design_folder': design_folder_name,
                    'ptm': ptm_value,
                    'iptm': iptm_value,
                    'cif_filename': 'N/A',
                    'sequence': 'N/A',
                    'sequence_length': 0,
                    'cif_path': 'N/A'
                })

        except (IOError, json.JSONDecodeError, IndexError) as e:
            logging.error(f"Could not process file {file_path}: {e}")
            continue # Skip to the next file

    # Write the collected data to a CSV file
    if not results_data:
        logging.info("No data was successfully extracted. CSV file will not be created.")
        return

    try:
        with open(OUTPUT_CSV_FILE, 'w', newline='', encoding='utf-8') as csvfile:
            # Define the header fields for the CSV
            fieldnames = ['c_folder', 'design_folder', 'ptm', 'iptm', 'cif_filename', 'sequence', 'sequence_length', 'cif_path']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            # Write the header and the data
            writer.writeheader()
            writer.writerows(results_data)
        
        logging.info(f"Successfully created CSV file: {os.path.abspath(OUTPUT_CSV_FILE)}")
        logging.info(f"Total entries written: {len(results_data)}")
        
        # Summary statistics
        sequences_found = len([r for r in results_data if r['sequence'] != 'N/A'])
        logging.info(f"Sequences successfully extracted: {sequences_found}")

    except IOError as e:
        logging.error(f"Failed to write to CSV file {OUTPUT_CSV_FILE}: {e}")


if __name__ == "__main__":
    main()