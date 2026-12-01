import asyncio
import json
import torch
import numpy as np
import random
import os
import uuid
import sys
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

import config
import sumo_rl
from agent import DQNAgent

app = FastAPI()

# Load the PyTorch agent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
agent = DQNAgent(state_dim=config.STATE_DIM, action_dim=config.ACTION_DIM)
checkpoint_path = "checkpoints/latest.pth"
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if 'model' in checkpoint:
        agent.policy_net.load_state_dict(checkpoint['model'])
    else:
        agent.policy_net.load_state_dict(checkpoint)
agent.policy_net.eval()
agent.epsilon = 0.0

# Mount the static files so assets can be loaded if needed, though we just need index.html
app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/")
def get_index():
    with open("index.html", "r") as f:
        return HTMLResponse(f.read())

class TrafficSimulation:
    def __init__(self, use_rl=True, label="sim"):
        self.use_rl = use_rl
        self.env = sumo_rl.SumoEnvironment(
            net_file="sumo_config/single-intersection.net.xml",
            route_file="sumo_config/single-intersection.rou.xml",
            use_gui=False,
            num_seconds=100000, # run indefinitely
            single_agent=True,
            sumo_warnings=False
        )
        self.state, _ = self.env.reset()
        self.step_count = 0
        self.traci = self.env.sumo
        self.spawn_prob = 0.035 # Default low traffic
        self.total_wait = 0.0
        
        # Directions mapping for dynamic spawning
        # North->South, South->North, East->West, West->East
        self.routes = [
            ("n_t", "t_s"),
            ("s_t", "t_n"), # wait, are these edges correct?
            ("e_t", "t_w"),
            ("w_t", "t_e")
        ]
        # We need to verify edge names from the net file.
        # single-intersection.net.xml has: n_t, t_s, w_t, t_e. 
        # Actually it only has N->S and W->E in the default net file! 
        # Updated to true 4-way intersection routes
        self.valid_routes = [
            ("n_t", "t_s"),
            ("s_t", "t_n"),
            ("w_t", "t_e"),
            ("e_t", "t_w")
        ]
        
    def set_congestion(self, value):
        # Value from 0 to 100. Map to spawn probability 0.01 to 0.5
        self.spawn_prob = 0.01 + (value / 100.0) * 0.49

    def dynamic_spawn(self):
        # Randomly inject vehicles based on spawn_prob
        for r_in, r_out in self.valid_routes:
            if random.random() < self.spawn_prob:
                v_id = f"dyn_{uuid.uuid4().hex[:8]}"
                route_id = f"r_{v_id}"
                try:
                    self.traci.route.add(route_id, [r_in, r_out])
                    self.traci.vehicle.add(v_id, route_id)
                except Exception as e:
                    pass

    def step(self):
        self.step_count += 1
        self.dynamic_spawn()
        
        ts_id = self.env.ts_ids[0]
        ts = self.env.traffic_signals[ts_id]
        
        if self.use_rl:
            action = agent.select_action(self.state)
        else:
            # Fixed timer logic (30 seconds = 30 steps if delta_time=1)
            steps_per_phase = 30
            num_phases = ts.num_green_phases
            action = ((self.step_count - 1) // steps_per_phase) % num_phases

        self.state, reward, terminated, truncated, info = self.env.step(action)
        
        # Gather telemetry
        queued = ts.get_total_queued()
        mean_wait = info.get("system_mean_waiting_time", 0.0)
        self.total_wait += mean_wait
        
        # Get all vehicles positions
        vehicles = []
        for veh_id in self.traci.vehicle.getIDList():
            x, y = self.traci.vehicle.getPosition(veh_id)
            angle = self.traci.vehicle.getAngle(veh_id)
            speed = self.traci.vehicle.getSpeed(veh_id)
            vehicles.append({"id": veh_id, "x": x, "y": y, "angle": angle, "speed": speed})
            
        # Get phase string (e.g. GGrr, yyrr, rrGG)
        phase_state = self.traci.trafficlight.getRedYellowGreenState(ts_id)
        
        return {
            "queued": queued,
            "wait": mean_wait,
            "phase": phase_state,
            "vehicles": vehicles
        }

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    # Create two isolated SUMO environments
    sim_rl = TrafficSimulation(use_rl=True, label="RL")
    sim_fixed = TrafficSimulation(use_rl=False, label="FIXED")
    
    try:
        while True:
            try:
                # Non-blocking check for messages (like congestion updates)
                data = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                msg = json.loads(data)
                if "congestion" in msg:
                    sim_rl.set_congestion(msg["congestion"])
                    sim_fixed.set_congestion(msg["congestion"])
            except asyncio.TimeoutError:
                pass
                
            rl_data = sim_rl.step()
            fixed_data = sim_fixed.step()
            
            payload = {
                "rl": rl_data,
                "fixed": fixed_data
            }
            
            await websocket.send_json(payload)
            # Send updates 2 times a second for smoother slower speed
            await asyncio.sleep(0.8)
            
    except WebSocketDisconnect:
        print("Client disconnected")
    except asyncio.CancelledError:
        print("Server shutdown, closing websocket loop.")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        sim_rl.env.close()
        sim_fixed.env.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
