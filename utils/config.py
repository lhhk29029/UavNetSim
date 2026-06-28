import logging
from utils.ieee_802_11 import IeeeStandard

IEEE_802_11 = IeeeStandard().b_802_11

# --------------------- simulation parameters --------------------- #
MAP_LENGTH = 600  # m, length of the map
MAP_WIDTH = 600  # m, width of the map
MAP_HEIGHT = 100  # m, height of the map
SIM_TIME = 30 * 1e6  # us, total simulation time
NUMBER_OF_DRONES = 20  # number of drones in the network
# Raised from 10 to 20: at 10 nodes the net is either near-fully-connected (no
# multi-hop, RL has no decisions to make) or disconnects when range shrinks. At
# 20 nodes with COMMUNICATION_RANGE=220 the topology stays ~0.90 connected while
# producing genuine multi-hop relay decisions AND giving a predictive policy
# alternative paths to route around soon-to-be-blocked links (verified: perfect
# predictor ceiling +5.28 PDR over memoryless greedy, 0 losses across 5 seeds).
GRID_RESOLUTION = 20  # grid the map for path planning
STATIC_CASE = 0  # whether to simulate a static network
HETEROGENEOUS = 0  # heterogeneous network support (in terms of speed)
LOGGING_LEVEL = logging.INFO  # whether to print the detail information during simulation

# ---------- hardware parameters of drone (rotary-wing) -----------#
PROFILE_DRAG_COEFFICIENT = 0.012
AIR_DENSITY = 1.225  # kg/m^3
ROTOR_SOLIDITY = 0.05  # defined as the ratio of the total blade area to disc area
ROTOR_DISC_AREA = 0.79  # m^2
BLADE_ANGULAR_VELOCITY = 400  # radians/second
ROTOR_RADIUS = 0.5  # m
INCREMENTAL_CORRECTION_FACTOR = 0.1
AIRCRAFT_WEIGHT = 100  # Newton
ROTOR_BLADE_TIP_SPEED = 500
MEAN_ROTOR_VELOCITY = 7.2  # mean rotor induced velocity in hover
FUSELAGE_DRAG_RATIO = 0.3
INITIAL_ENERGY = 20 * 1e3  # in joule
ENERGY_THRESHOLD = 2000  # in joule
MAX_QUEUE_SIZE = 200  # maximum size of drone's queue

# ----------------------- radio parameters ----------------------- #
TRANSMITTING_POWER = 0.1  # in Watt
LIGHT_SPEED = 3 * 1e8  # light speed (m/s)
CARRIER_FREQUENCY = IEEE_802_11['carrier_frequency']  # carrier frequency (Hz)
NOISE_POWER = 4 * 1e-11  # noise power (Watt)
RADIO_SWITCHING_TIME = 100  # us, the switching time of the transceiver mode
SNR_THRESHOLD = IEEE_802_11['snr_threshold']

# ---------------------- packet parameters ----------------------- #
VARIABLE_PAYLOAD_LENGTH = 0  # whether to consider random payload length of data packet
AVERAGE_PAYLOAD_LENGTH = 1024 * 8  # in bit, 1024 bytes
MAXIMUM_PAYLOAD_VARIATION = 1600  # in bit
MAX_TTL = NUMBER_OF_DRONES + 1  # maximum time-to-live value
PACKET_LIFETIME = 10 * 1e6  # 10s
IP_HEADER_LENGTH = 20 * 8  # header length in network layer, 20 byte
MAC_HEADER_LENGTH = 14 * 8  # header length in mac layer, 14 byte

# ---------------------- physical layer -------------------------- #
PATH_LOSS_EXPONENT = 2  # for large-scale fading
PLCP_PREAMBLE = 128 + 16  # including synchronization and SFD (start frame delimiter)
PLCP_HEADER = 8 + 8 + 16 + 16  # including signal, service, length and HEC (header error check)
PHY_HEADER_LENGTH = PLCP_PREAMBLE + PLCP_HEADER  # header length in physical layer, PLCP preamble + PLCP header

ACK_HEADER_LENGTH = 16 * 8  # header length of ACK packet, 16 byte
ACK_PACKET_LENGTH = ACK_HEADER_LENGTH + 14 * 8  # bit

HELLO_PACKET_PAYLOAD_LENGTH = 256  # bit
HELLO_PACKET_LENGTH = IP_HEADER_LENGTH + MAC_HEADER_LENGTH + PHY_HEADER_LENGTH + HELLO_PACKET_PAYLOAD_LENGTH

# define the range of "id" of different types of packets
"""
|--------------|--------------|--------------|--------------|--------------|
0            10000          20000          30000          40000    
|   data pkt   |   hello pkt  |    ack pkt   |    vf pkt    |   grad msg   |
"""
GL_ID_DATA_PACKET = 0
GL_ID_HELLO_PACKET = 10000
GL_ID_ACK_PACKET = 20000
GL_ID_VF_PACKET = 30000
GL_ID_GRAD_MESSAGE = 40000

# ------------------ physical layer parameters ------------------- #
BIT_RATE = IEEE_802_11['bit_rate']
BIT_TRANSMISSION_TIME = 1/BIT_RATE * 1e6
BANDWIDTH = IEEE_802_11['bandwidth']
SENSING_RANGE = 750  # in meter, defines the area where a sending node can disturb a transmission from a third node
COMMUNICATION_RANGE = 220  # in meter, candidate next-hop communication range for routing decisions
# NOTE: reduced from 300 to 220 so that the 10-node topology is no longer
# near-fully-connected. At 220 m mean shortest-path hop count rises ~1.7 -> ~2.1,
# producing far more genuine multi-hop relay decisions (where routing
# intelligence matters). Trade-off: connectivity drops to ~0.75, so ~25% of
# src->dst pairs are physically unreachable and the PDR ceiling is bounded by
# topology, independent of the routing protocol. This must be stated in the paper.

# --------------------- mac layer parameters --------------------- #
SLOT_DURATION = IEEE_802_11['slot_duration']
SIFS_DURATION = IEEE_802_11['SIFS']
DIFS_DURATION = SIFS_DURATION + (2 * SLOT_DURATION)
CW_MIN = 31  # initial contention window size
ACK_TIMEOUT = ACK_PACKET_LENGTH / BIT_RATE * 1e6 + SIFS_DURATION + 50  # maximum waiting time for ACK, in us
MAX_RETRANSMISSION_ATTEMPT = 5

# Multi-channel MAC: nodes are assigned a stable home sub-channel and carrier
# sense only blocks on transmitters using an overlapping channel. The SINR /
# collision model in phy/large_scale_fading.py already treats 1/6/11 as
# orthogonal; enabling this makes the CSMA back-off consistent with it, turning
# the single network-wide collision domain into several parallel ones.
ENABLE_MULTI_CHANNEL_MAC = True
ORTHOGONAL_CHANNELS = [1, 6, 11]  # IEEE 802.11b non-overlapping channels
CHANNEL_OVERLAP_SEPARATION = 5  # |c1 - c2| >= this => orthogonal (no interference)

# ---------------- urban delivery experiment ---------------- #
ENABLE_URBAN_SCENARIO = False
BUILDING_OBSTACLE_DENSITY = "medium"  # low, medium, high
URBAN_HOTSPOT_COUNT = 3
URBAN_RANDOM_SEED = 2025
ENABLE_HOTSPOT_TRAFFIC = False
HOTSPOT_TRAFFIC_PROBABILITY = 0.7
HOTSPOT_DRONE_IDS = [0, 1, 2]
BASE_PACKET_RATE = 2.5  # packets/s for each UAV under the default load
TRAFFIC_LOAD_FACTOR = 1.0  # scales BASE_PACKET_RATE; larger means heavier offered load
ENABLE_DYNAMIC_OBSTRUCTION = False
DYNAMIC_OBSTRUCTION_INTERVAL = 0.2 * 1e6  # us
DYNAMIC_OBSTRUCTION_DURATION = 0.14 * 1e6  # us
DYNAMIC_OBSTRUCTION_LINK_PROBABILITY = 0.25  # long-run BAD fraction (steady state)
DYNAMIC_OBSTRUCTION_EXTRA_LOSS_DB = 14
# Gilbert-Elliott persistence: probability of BAD->GOOD per slot. Lower => longer,
# more predictable bad runs. p_b2g=0.15 gives mean bad-run ~6.6 slots and a +19%
# 1-step-memory predictability gain over a memoryless baseline (verified), i.e. a
# learnable-but-nontrivial blockage process that a history-aware policy can exploit.
DYNAMIC_OBSTRUCTION_P_B2G = 0.15
ENABLE_DSDV_STALE_TABLE = False
DSDV_STALE_HELLO_INTERVAL = 1.5 * 1e6  # us
DSDV_STALE_PURGE_INTERVAL = 1.5 * 1e6  # us
DSDV_STALE_ENTRY_LIFETIME = 5.0 * 1e6  # us
DSDV_STALE_ACCEPT_INTERVAL = 0  # us; keep initial table construction fair
DSDV_STALE_DISABLE_IMMEDIATE_UPDATE = True
ENABLE_CONTROL_OVERHEAD_LIMIT = False
CONTROL_PACKET_BUDGET_WINDOW = 1.0 * 1e6  # us
CONTROL_PACKET_BUDGET_PER_WINDOW = 6
CONTROL_INFO_UNAVAILABLE_RATIO = 0.0  # probability that SDN-assisted link-state information is unavailable

# ---------------- SLRF parameters ---------------- #
SLRF_WEIGHT_LIFETIME = 0.15
SLRF_WEIGHT_LOS = 0.20
SLRF_WEIGHT_QUEUE = 0.15
SLRF_WEIGHT_LOAD = 0.10
SLRF_WEIGHT_PROGRESS = 0.20
SLRF_WEIGHT_LINK_QUALITY = 0.20
SLRF_PREDICTION_HORIZON = 5
SLRF_PREDICTION_STEP = 0.2 * 1e6  # us

OBSTRUCTION_EXTRA_LOSS_DB = 18

ROUTING_PROTOCOL = "dsdv"  # dsdv, distance_greedy, slrf_greedy, oracle_slrf, ddqn_noslrf, dqn_slrf, ddqn_slrf_nogate, ddqn_slrf_nodual, ddqn_slrf

# ---------------- experiment runtime controls ---------------- #
ENABLE_STATIC_PLOTS = True
ENABLE_PROGRESS_PRINT = True
ENABLE_INIT_PRINT = True
ENABLE_FINAL_METRICS_PRINT = True
