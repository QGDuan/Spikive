# Use contiguous sections of the original sequences. Endpoints are exclusive.
SPECS = {
    "room": ("mipnerf_dataset/room", 0, 39),
    "truck": ("tt_dataset/Truck", 42, 81),
    "bonsai": ("mipnerf_dataset/bonsai", 98, 137),
    "garden": ("mipnerf_dataset/garden", 13, 52),
    "lounge": ("mipnerf_dataset/room", 158, 197),
    "horse": ("tt_dataset/Horse", 51, 90),
}

PAIRS = {'room':[12,16], 'truck':[61,66], 'bonsai':[117,122], 'garden':[31,36], 'lounge':[180,185], 'horse':[68,73]}
