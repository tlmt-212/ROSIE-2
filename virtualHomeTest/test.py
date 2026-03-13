
import sys
sys.path.append('../simulation')
from comm_unity import UnityCommunication

script = [
    #### Video retrieve ####
    '<char0> [Find] <Bed> (1) | <char1> [Find] <clothespile> (1)',
    '<char0> [Sit] <Bed> (1) | <char1> [Grab] <clothespile> (1)',
    '<char0> [standup] | <char1> [Find] <clothespants> (2)',
    '<char0> [Find] <Door> (1) | <char1> [Grab] <clothespants> (2)',
    '<char0> [Open] <Door> (1) | <char1> [Find] <bed> (1)',
    '<char0> [Walk] <LightSwitch> (1) | <char1> [Put] <clothespile> (1) <bed> (1)',
    '<char0> [SwitchOn] <LightSwitch> (1) | <char1> [Put] <clothespants> (2) <bed> (1)',
    '<char0> [Find] <bathtub> (1) | <char1> [Find] <pillow> (5)',
    '<char0> [Find] <Faucet> (1) | <char1> [Find] <pillow> (6)',
    '<char0> [Find] <towel> (1) | <char1> [Find] <pillow> (5)',
    '<char0> [Grab] <towel> (1) | <char1> [Grab] <pillow> (5)',

    '<char1> [Find] <pillow> (6)',
    '<char1> [Grab] <pillow> (6)',
    '<char1> [Find] <closet> (2)',
    '<char1> [PutIn] <pillow> (5) <closet> (2)',
    '<char1> [PutIn] <pillow> (6) <closet> (2)',

    '<char1> [Find] <tv> (1)',
    '<char1> [SwitchOn] <tv> (1)',

    '<char1> [Walk] <Microwave> (1)',
    '<char1> [Open] <Microwave> (1)',
    '<char1> [Find] <pie> (1)',
    '<char1> [Grab] <pie> (1)',
    '<char1> [Walk] <Microwave> (1)',
    '<char1> [PutIn] <pie> (1) <Microwave> (1)',
    '<char1> [Close] <Microwave> (1)',
    '<char1> [SwitchOn] <Microwave> (1)',

    '<char1> [Find] <Cereal> (1)',
    '<char1> [Grab] <Cereal> (1)',
    '<char1> [Find] <dishbowl> (1)',
    '<char1> [Grab] <dishbowl> (1)',
    '<char1> [Walk] <Kitchentable> (1)',
    '<char1> [Put] <Cereal> (1) <Kitchentable> (1)',
    '<char1> [Put] <dishbowl> (1) <Kitchentable> (1)',

    #### Video Context ####
    ### BOT
    # # Stay in Bed
    # '<char0> [Find] <bed> (1)',
    # '<char0> [Walk] <bed> (1)', # Ensure close to bed before sitting

    # # Waking up
    # '<char0> [Sit] <bed> (1)',

    # # # Personal Hygiene
    # '<char0> [StandUp]', # Get out of bed
    # '<char0> [Find] <Door> (1)',
    # '<char0> [Open] <Door> (1)',
    # '<char0> [Find] <bathroomcounter> (1)',
    # '<char0> [Walk] <bathroomcounter> (1)', # Walk to the bathroom counter
    # '<char0> [Find] <faucet> (1)',
    # '<char0> [Touch] <faucet> (1)', # Start water
    # '<char0> [Touch] <faucet> (1)', # Simulates washing face/hands
    # '<char0> [Touch] <faucet> (1)', # Simulates washing face/hands
    # '<char0> [SwitchOff] <faucet> (1)', # Turn off water

    # # Dressing
    # # '<char0> [Find] <clothespile> (1)', 
    # # '<char0> [Grab] <clothespile> (1)', # Grab clothes
    # # '<char0> [Touch] <clothespile> (1)', # Simulates putting on clothes
    # # '<char0> [Put] <clothespile> (1) <bathroomcounter> (1)', # Put down any remaining pile

    # # # Drink Water
    # '<char0> [Find] <sink> (1)', # Using kitchen sink
    # '<char0> [Walk] <sink> (1)',
    # '<char0> [Find] <faucet> (2)', # Kitchen faucet
    # '<char0> [Find] <dishbowl> (1)',
    # '<char0> [Grab] <dishbowl> (1)', # Grab container
    # '<char0> [Find] <faucet> (2)', # Kitchen faucet
    # '<char0> [Touch] <faucet> (2)', # Assumed action to fill/get water
    # '<char0> [Drink] <dishbowl> (1)',
    # '<char0> [Touch] <faucet> (2)', # Assumed action to fill/get water
    # '<char0> [Put] <dishbowl> (1) <sink> (1)', # Put down the container

    # # Prepare Breakfast
    # '<char0> [Find] <pie> (1)',
    # '<char0> [Grab] <pie> (1)',
    # '<char0> [Find] <microwave> (1)',
    # '<char0> [Walk] <microwave> (1)',
    # '<char0> [Open] <microwave> (1)',
    # '<char0> [PutIn] <pie> (1) <microwave> (1)',
    # '<char0> [Close] <microwave> (1)',
    # '<char0> [SwitchOn] <microwave> (1)',
    # '<char0> [LookAt] <microwave> (1)', # Simulates waiting/monitoring


    # # Watch TV
    # '<char0> [Find] <tv> (1)',
    # '<char0> [Walk] <tv> (1)',
    # '<char0> [SwitchOn] <tv> (1)',
    # '<char0> [Find] <sofa> (1)',
    # '<char0> [Walk] <sofa> (1)',
    # '<char0> [Sit] <sofa> (1)',
    # '<char0> [LookAt] <tv> (1)', # Simulates watching TV
    # '<char0> [StandUp]',
    # '<char0> [Find] <tv> (1)',
    # '<char0> [SwitchOff] <tv> (1)',

    # # Eat Breakfast
    # '<char0> [Find] <microwave> (1)',
    # '<char0> [Open] <microwave> (1)',
    # '<char0> [Find] <pie> (1)',
    # '<char0> [Grab] <pie> (1)',
    # '<char0> [Find] <chair> (5)',
    # '<char0> [Walk] <chair> (5)',
    # '<char0> [Sit] <chair> (5)',
    # '<char0> [StandUp]', # Finish breakfast
    # '<char0> [Find] <sink> (1)', # Kitchen faucet
    # '<char0> [Put] <pie> (1) <sink> (1)', # Put down the container


    # Working
    '<char0> [Find] <computer> (1)',
    '<char0> [Walk] <computer> (1)',
    '<char0> [SwitchOn] <computer> (1)',
    '<char0> [Find] <keyboard> (1)',
    '<char0> [Touch] <keyboard> (1)', # Simulates starting work


]

print('Starting Unity...')
comm = UnityCommunication()

print('Starting scene...')
comm.reset()

# Add a first-person camera BEFORE adding the character
comm.add_character_camera(
    position=[0, 1.6, -2],
    rotation=[15, 0, 0],
    name='CAM_CHAR0')

print(comm.character_cameras())

# Now add character
comm.add_character('Chars/Female4', initial_room='bedroom')
comm.add_character('Chars/Male2', initial_room='bedroom')


print('Generating video from first-person view...')
comm.render_script(
    script,
    recording=True,
    find_solution=True,
    camera_mode=["PERSON_FROM_BACK"]  # PERSON_FROM_BACK
)

print('Generated, check simulation/unity_simulator/output/')

# Categories you want to extract class names from
target_categories = [
    "Characters", "Floor", "Rooms" 
]
#    "Appliances", "Windows", "Lamps", "Decor", "Furniture", "Food", "Doors", "Electronics"

# Get environment graph
success, graph = comm.environment_graph()
nodes = graph.get("nodes", [])
edges = graph.get("edges", [])
# Dictionary to store results
category_classes = {cat: [] for cat in target_categories}

# Extract class names grouped by category
for node in nodes:
    category = node.get("category", "").capitalize()
    class_name = node.get("class_name", "")
    id = node.get("id", "")


    if category in category_classes:
        category_classes[category].append((class_name, id))
    else:
        print(category)

# Remove empty categories
category_classes = {k: v for k, v in category_classes.items() if v}

print(category_classes)
for edge in edges:
    if edge["from_id"] == 308:
        print(edge)

# import json
# import sys
# sys.path.append('../simulation')
# from comm_unity import UnityCommunication

# # Start Unity (headless for speed)
# comm = UnityCommunication(no_graphics=False)

# comm.add_character('Chars/Female1')

# program = ['<char0> [Walk] <tv> (1)', '<char0> [switchon] <tv> (1)', '<char0> [Walk] <sofa> (1)', '<char0> [Sit] <sofa> (1)', '<char0> [Watch] <tv> (1)']


# # Categories to exclude
# excluded_categories = {"Characters", "Rooms", "Floor", "Walls", "Ceiling"}

# def clean_state(state):
#     """Remove unwanted fields, categories, and nodes with empty states from state graph."""
#     cleaned_nodes = []
#     for node in state.get("nodes", []):
#         if node.get("category") in excluded_categories:
#             continue
#         if not node.get("states"):  # skip nodes with empty states
#             continue
#         node.pop("obj_transform", None)
#         node.pop("bounding_box", None)
#         cleaned_nodes.append(node)
#     state["nodes"] = cleaned_nodes
#     return state

# # Run the program step-by-step to log intermediate states
# events = []
# for step in program:
#     success, message = comm.render_script([step], find_solution=True)
#     if not success:
#         print(f"Step failed: {step} - {message}")
#         break
    
#     # Get current environment graph after each step
#     env_success, state = comm.environment_graph()
#     if env_success:
#         events.append({
#             "action": step,
#             "state": clean_state(state)
#         })
#     else:
#         print(f"Failed to get state after: {step}")

# # Save to JSON
# with open("coffee_routine_log.json", "w") as f:
#     json.dump(events, f, indent=2)

# print("Saved log to coffee_routine_log.json")