"""graphsim: a routing-level (NetworkX-style) UAV network simulator.

Purpose: a deliberately routing-dominant abstraction where PDR / delay are
governed by routing decisions, link dynamics, and congestion -- NOT by
MAC-layer (CSMA/SINR/ACK) randomness. This is the standard abstraction level
for DRL-routing research; it lets routing intelligence actually move the
metrics, unlike the full-stack SimPy model where MAC noise (~50% PDR floor)
swamps the routing signal.

Reuses ideas from UavNetSim (GaussMarkov3D mobility, Gilbert-Elliott dynamic
obstruction, SLRF link features) but drops the per-hop physical-layer coin
flips.
"""
