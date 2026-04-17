import time
from ping3 import ping
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Target host to ping (change if needed)
HOST = "google.com"

# Lists to store ping times and timestamps
timestamps = []
latencies = []

# Set the maximum number of points on the graph
MAX_POINTS = 50

# Create the plot
plt.style.use('seaborn-v0_8-darkgrid')
fig, ax = plt.subplots()
line, = ax.plot([], [], label=f'Latency to {HOST}')
ax.set_ylabel('Latency (ms)')
ax.set_xlabel('Time (HH:MM:SS)')
ax.set_title('Real-Time Network Latency Monitor')
ax.legend()


# Function to update the plot
def update(frame):
    latency = ping(HOST, unit='ms')
    now = time.strftime('%H:%M:%S')

    if latency is None:
        latency = 0  # or use -1 to indicate packet loss

    timestamps.append(now)
    latencies.append(latency)

    if len(timestamps) > MAX_POINTS:
        timestamps.pop(0)
        latencies.pop(0)

    line.set_data(range(len(latencies)), latencies)
    ax.set_xlim(0, len(latencies))
    ax.set_ylim(0, max(latencies) + 50)
    ax.set_xticks(range(len(timestamps)))
    ax.set_xticklabels(timestamps, rotation=45, ha='right', fontsize=8)

    return line,


# Animate
ani = FuncAnimation(fig, update, interval=1000)  # Update every 1000ms
plt.tight_layout()
plt.show()
