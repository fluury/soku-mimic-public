"""
Collection of Oversampling functions.
Used to experiment with oversampling certain situations to see how the model learns.
Again, practical tests have shown that this didn't really work well, so I don't recommend using it.
"""

import random
from SokuMimic.logger import get_logger

from SokuMimic.config_manager import get_config
from collections import defaultdict
from numpy.random import default_rng

rng = default_rng()

def categorize_by_tag(data_pairs, verbose=False, prev_distribution=None):
    # Categorize data_pairs by tags.
    categorized_pairs = defaultdict(list)
    for pair in data_pairs:
        # Cat. Single Tags
        for tag in pair["tags"]:
            categorized_pairs[tag.name].append(pair)

    # Convert to trad. dict + return stats
    # Keys = Tag.Name
    # Value = List of sequences that satisfy the category requirement
    categorized_pairs = dict(categorized_pairs)

    distribution = {}
    for tag, items in categorized_pairs.items():
        if verbose:
            output_string = f"Category {tag} | {len(items)} | "
            if prev_distribution is not None:
                output_string += f"{prev_distribution[tag]:.2f} -> {(len(items) / len(data_pairs)):.2f}"
            else:
                output_string += f"{(len(items) / len(data_pairs)):.2f}"
            print(output_string)
        distribution[tag] = (len(items) / len(data_pairs))

    return categorized_pairs, distribution


def create_target_quota_dataset(data_pairs, verbose=False):
    """
    Using the Quotas defined in the config as well as the tagged data_pairs, this function tries to create a
    "Target Quota Dataset" using oversampling.
    """
    config = get_config()
    quotas = config["DATA_SETTINGS"]["TAG_QUOTAS"]
    tags = [tag for tag, quota in quotas.items()]
    logger = get_logger()

    original_size = len(data_pairs)

    new_data_pairs = []
    # Print Dataset before for reference
    logger.info("### STARTER DATASET: #####################")
    categorized_pairs, distribution = categorize_by_tag(data_pairs, verbose=True)
    logger.info("########################################")

    for tag in tags:
        target_sample_count = round(original_size*quotas[tag])
        tag_samples = categorized_pairs[tag]

        if verbose:
            logger.info(f" ----- {tag} ------")
            logger.info("target count: "+str(target_sample_count))
            logger.info("tag samples: "+str(len(tag_samples)))

        # If we have enough tag samples, slice the thing until target count
        if len(tag_samples) >= target_sample_count:
            new_data_pairs.extend(tag_samples[:target_sample_count])
        else:
            # If the list doesnt have enough, take the entire thing + randomly sample the rest
            new_set = tag_samples[:]
            while len(new_set) < target_sample_count:
                new_set.append(random.choice(tag_samples))
            new_data_pairs.extend(new_set)

    # Return final dataset stats (always)
    logger.info("### NEW DATASET: #####################")
    categorize_by_tag(new_data_pairs, verbose=True, prev_distribution=distribution)
    logger.info("########################################")

    return new_data_pairs
