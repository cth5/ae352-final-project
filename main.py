#===========================================
# AE352 FINAL PROJECT
#===========================================

#IMPORT LIBRARIES
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
import pandas as pd

#This is where the equations of motion, graphing, and such will go

#Baseline assumptions

target_mass = 2 #kg
g = 9.81 #m/s^2
target_weight = 2 * g
TWR = 2 #thrust to weight ratio, unitless, essentially a safety factor
target_thrust = TWR * target_weight
print(target_thrust)