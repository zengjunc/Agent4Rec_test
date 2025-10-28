import json
import os
import matplotlib.pyplot as plt
import numpy as np
import logging

def setup_logging():
    """Set up logging to both console and file."""
    logger = logging.getLogger('plot_user_id')
    logger.setLevel(logging.INFO)
    logger.handlers = []  # Clear existing handlers

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(stream_handler)

    log_file = 'plot_user_id.log'
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(file_handler)
    return logger

def load_json_file(file_path):
    """Load user IDs from the keys of a JSON file."""
    logger = logging.getLogger('plot_user_id')
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        user_ids = []
        for key in data.keys():
            try:
                user_id = int(key)
                user_ids.append(user_id)
            except ValueError:
                logger.warning(f"Key '{key}' in {file_path} is not a valid integer, skipping.")
        logger.info(f"Loaded {len(user_ids)} user IDs from {file_path}")
        return user_ids
    except Exception as e:
        logger.error(f"Error loading {file_path}: {e}")
        return []

def get_unique_user_ids(folder_configs):
    """Calculate unique user IDs for each model (not shared with other models)."""
    logger = logging.getLogger('plot_user_id')
    user_id_sets = {}
    for name, path in folder_configs.items():
        if path:
            user_ids = load_json_file(path)
            user_id_sets[name] = set(user_ids)
        else:
            user_id_sets[name] = set()
            logger.warning(f"No user IDs for {name} (path: {path})")
    
    unique_user_ids = {}
    for name in user_id_sets:
        other_sets = [user_id_sets[other_name] for other_name in user_id_sets if other_name != name]
        unique_user_ids[name] = list(user_id_sets[name] - set.union(*other_sets)) if other_sets else list(user_id_sets[name])
        if not unique_user_ids[name]:
            logger.warning(f"{name} has no unique user IDs (all IDs shared or empty).")
    return unique_user_ids

def plot_user_id_distribution(folder_configs, unique_only=False, output_path='user_id_parallel_scatter.png', segment_size=5000):
    """Plot scatter of user IDs across folders, optionally showing only unique IDs.
       If unique_only=True and IDs are large, split into multiple subplots (each showing range of 5000 IDs).
    """
    logger = logging.getLogger('plot_user_id')
    colors = ['blue', 'red', 'green', 'purple', 'orange', 'brown', 'pink', 'gray']

    # Load user IDs
    if unique_only:
        user_ids_dict = get_unique_user_ids(folder_configs)
        all_user_ids_dict = {}
        for name, path in folder_configs.items():
            if path:
                all_user_ids_dict[name] = load_json_file(path)
            else:
                all_user_ids_dict[name] = []
    else:
        user_ids_dict = {}
        for name, path in folder_configs.items():
            if path:
                user_ids_dict[name] = load_json_file(path)
            else:
                user_ids_dict[name] = []

    # Log stats
    for name, user_ids in user_ids_dict.items():
        logger.info(f"{name}: {'Unique' if unique_only else 'All'} user IDs = {len(user_ids)}")
        if unique_only and name in all_user_ids_dict:
            total_users = len(all_user_ids_dict[name])
            ratio = len(user_ids) / total_users if total_users > 0 else 0
            logger.info(f"{name}: Unique/All = {len(user_ids)} / {total_users} = {ratio:.2%}")

    # ✅ If unique_only, split into smaller ID range subplots
    all_ids = [uid for ids in user_ids_dict.values() for uid in ids]
    if unique_only and all_ids:
        min_id, max_id = min(all_ids), max(all_ids)
        num_segments = (max_id - min_id) // segment_size + 1
        logger.info(f"User ID range: {min_id} - {max_id}, total {num_segments} segments of {segment_size} each.")

        for seg in range(num_segments):
            seg_min = min_id + seg * segment_size
            seg_max = seg_min + segment_size
            logger.info(f"Plotting segment {seg+1}/{num_segments}: ID {seg_min} - {seg_max}")

            plt.figure(figsize=(12, 6))
            plotted_models = []

            for i, (folder_name, _) in enumerate(folder_configs.items()):
                user_ids = [uid for uid in user_ids_dict.get(folder_name, []) if seg_min <= uid < seg_max]
                if user_ids:
                    y_values = [i + 1] * len(user_ids)
                    plt.scatter(user_ids, y_values, alpha=0.5, color=colors[i % len(colors)],
                                label=folder_name, edgecolor='black', s=50)
                    plotted_models.append(folder_name)

            plt.title(f"Unique User ID Distribution (Segment {seg+1}/{num_segments})", fontsize=14)
            plt.xlabel('User ID', fontsize=12)
            plt.ylabel('Hit', fontsize=12)
            plt.yticks(range(1, len(folder_configs) + 1), list(folder_configs.keys()))
            plt.legend(title='Models', labels=plotted_models)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            seg_output = output_path.replace('.png', f'_seg{seg+1}.png')
            plt.savefig(seg_output, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved segment plot: {seg_output}")
    else:
        # Normal single plot
        plt.figure(figsize=(12, 6))
        plotted_models = []
        for i, (folder_name, _) in enumerate(folder_configs.items()):
            user_ids = user_ids_dict.get(folder_name, [])
            if user_ids:
                y_values = [i + 1] * len(user_ids)
                plt.scatter(user_ids, y_values, alpha=0.5, color=colors[i % len(colors)],
                            label=folder_name, edgecolor='black', s=50)
                plotted_models.append(folder_name)

        plt.title(f"{'Unique' if unique_only else 'All'} User ID Distribution", fontsize=14)
        plt.xlabel('User ID', fontsize=12)
        plt.ylabel('Hit', fontsize=12)
        plt.yticks(range(1, len(folder_configs) + 1), list(folder_configs.keys()))
        plt.legend(title='Models', labels=plotted_models)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Plot saved to {output_path}")

def main():
    logger = setup_logging()

    folder_configs = {
        'SASRec': 'SASRec/original_user_ids.json',
        'GRU4Rec': 'GRU4Rec/original_user_ids.json',
        'LightGCN': 'LightGCN/original_user_ids.json',
        'BERT4Rec': 'BERT4Rec/original_user_ids.json',
        'SparseNet': 'SparseNet/original_user_ids.json',
    }

    for name, path in folder_configs.items():
        if not os.path.exists(path):
            logger.warning(f"File {path} does not exist. Skipping {name}.")
            folder_configs[name] = None

    folder_configs = {k: v for k, v in folder_configs.items() if v is not None}
    if not folder_configs:
        logger.error("No valid JSON files found. Please check the paths.")
        return

    plot_user_id_distribution(folder_configs, unique_only=False, output_path='user_id_parallel_scatter.png')
    plot_user_id_distribution(folder_configs, unique_only=True, output_path='unique_user_id_parallel_scatter.png', segment_size=5000)

if __name__ == "__main__":
    main()
