import json
import pickle
import os
import numpy as np

def load_user_id_map(pkl_path):
    """Load the user ID mapping from a pickle file."""
    with open(pkl_path, 'rb') as f:
        user_id_map = pickle.load(f)
    return user_id_map

def reverse_map_user_ids(json_path, user_id_map):
    """Read JSON file and reverse map user IDs to original IDs."""
    # Load JSON file
    with open(json_path, 'r') as f:
        predictions = json.load(f)
    
    # Create reverse mapping (remapped ID -> original ID)
    reverse_user_id_map = {str(v): k for k, v in user_id_map.items()}
    
    # Extract remapped user IDs from JSON
    remapped_user_ids = list(predictions.keys())
    
    # Map back to original user IDs
    original_user_ids = {}
    for remapped_id in remapped_user_ids:
        if remapped_id in reverse_user_id_map:
            # Convert numpy.int64 to Python int
            original_id = reverse_user_id_map[remapped_id]
            if isinstance(original_id, np.integer):
                original_id = int(original_id)
            original_user_ids[remapped_id] = original_id
        else:
            print(f"Warning: Remapped user ID {remapped_id} not found in user_id_map")
    
    return original_user_ids

def save_original_user_ids(original_user_ids, output_path):
    """Save the original user IDs to a JSON file."""
    with open(output_path, 'w') as f:
        json.dump(original_user_ids, f, indent=4)

def main():
    # File paths
    model_name = 'BERT4Rec'  # Change this to the desired model name
    loss = 'ce'
    json_path = f'{model_name}/test_results_{model_name}_{loss}.json'  # Path to your JSON file with predictions
    user_id_map_path = '/home/zengjunchao/code/Agent4Rec/datasets/Beauty/raw_data/user_id_map.pkl'  # Path to user_id_map.pkl
    output_path = f'{model_name}/original_user_ids.json'  # Path to save the output
    
    # Load user ID mapping
    user_id_map = load_user_id_map(user_id_map_path)
    
    # Reverse map user IDs
    original_user_ids = reverse_map_user_ids(json_path, user_id_map)
    
    # Save the results
    save_original_user_ids(original_user_ids, output_path)
    print(f"Original user IDs saved to {output_path}")
    
    # Print results for verification
    print("Original user IDs:")
    for remapped_id, original_id in original_user_ids.items():
        print(f"Remapped ID: {remapped_id} -> Original ID: {original_id}")

if __name__ == "__main__":
    main()