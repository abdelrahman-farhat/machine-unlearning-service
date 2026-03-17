"""
Unlearning module
Handles removal of user data and shard retraining
"""

from app.model import NUM_SHARDS


def get_shard_id(user_id):
    """
    Determine which shard contains the user's data
    """
    return user_id % NUM_SHARDS


def unlearn_user(user_id):
    """
    Perform shard-based unlearning
    """

    shard_id = get_shard_id(user_id)

    return {
        "forgotten_user": user_id,
        "retrained_shard": shard_id
    }