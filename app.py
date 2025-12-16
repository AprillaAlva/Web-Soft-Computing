from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)
CORS(app)

@app.route('/')
def index_page():
    return render_template('index.html')

@app.route('/tugas1')
def tugas1_page():
    return render_template('tugas1.html')

@app.route('/sugeno')
def sugeno_page():
    return render_template('sugeno.html')

@app.route('/ga_knapsack')
def ga_knapsack_page():
    return render_template('ga_knapsack.html')

@app.route('/tsp')
def tsp_page():
    return render_template('tsp.html')

# 1. Data Masalah Knapsack
items = {
    'A': {'weight': 7, 'value': 5},
    'B': {'weight': 2, 'value': 4},
    'C': {'weight': 1, 'value': 7},
    'D': {'weight': 9, 'value': 2},
}
capacity = 15
item_list = list(items.keys())
n_items = len(item_list)

def decode(chromosome):
    total_weight = 0
    total_value = 0
    chosen_items = []
    for gene, name in zip(chromosome, item_list):
        if gene == 1:
            total_weight += items[name]['weight']
            total_value += items[name]['value']
            chosen_items.append(name)
    return chosen_items, total_weight, total_value

def fitness(chromosome):
    _, total_weight, total_value = decode(chromosome)
    if total_weight <= capacity:
        return total_value
    else:
        return 0 

def roulette_selection(population, fitnesses):
    total_fit = sum(fitnesses)
    if total_fit == 0:
        return random.choice(population)
    pick = random.uniform(0, total_fit)
    current = 0
    for chrom, fit in zip(population, fitnesses):
        current += fit
        if current > pick:
            return chrom
    return population[-1]

def crossover(p1, p2):
    if len(p1) != len(p2):
        raise ValueError("Parent length mismatch")
    point = random.randint(1, len(p1) - 1)
    child1 = p1[:point] + p2[point:]
    child2 = p2[:point] + p1[point:]
    return child1, child2

def mutate(chromosome, mutation_rate=0.1):
    return [1 - g if random.random() < mutation_rate else g for g in chromosome]

def genetic_algorithm(pop_size, generations, crossover_rate, mutation_rate, elitism, use_seed):
    
    if use_seed:
        random.seed(42)
    else:
        random.seed(None) 
        
    log_output = [] 
    
    population = [[random.randint(0, 1) for _ in range(n_items)] for _ in range(pop_size)]
    log_output.append("Populasi Awal (Contoh): " + str(population[0]))
    log_output.append("==============================================")

    for gen in range(generations):
        fitnesses = [fitness(ch) for ch in population]

        best_index = fitnesses.index(max(fitnesses))
        best_chrom = population[best_index]
        best_fit = fitnesses[best_index]
        best_items, w, v = decode(best_chrom)

        log_output.append(f"Generasi {gen+1}:")
        log_output.append(f"  Terbaik: {best_chrom} | Item: {best_items}")
        log_output.append(f"  Berat: {w} | Nilai: {v} | Fitness: {best_fit}")
        log_output.append("----------------------------------------------")

        new_population = []
        if elitism:
            new_population.append(best_chrom)

        while len(new_population) < pop_size:
            parent1 = roulette_selection(population, fitnesses)
            parent2 = roulette_selection(population, fitnesses)

            if random.random() < crossover_rate:
                child1, child2 = crossover(parent1, parent2)
            else:
                child1, child2 = parent1[:], parent2[:]

            child1 = mutate(child1, mutation_rate)
            child2 = mutate(child2, mutation_rate)
            new_population.extend([child1, child2])

        population = new_population[:pop_size]

    fitnesses = [fitness(ch) for ch in population]
    best_index = fitnesses.index(max(fitnesses))
    best_chrom = population[best_index]
    best_items, w, v = decode(best_chrom)

    log_output.append(f"\n=== HASIL AKHIR ===")
    log_output.append(f"Kromosom terbaik: {best_chrom}")
    log_output.append(f"Item terpilih: {best_items}")
    log_output.append(f"Total berat: {w} kg")
    log_output.append(f"Total nilai: {v}")
    log_output.append(f"Fitness akhir: {fitness(best_chrom)}")
    
    return log_output 

# LOGIKA TSP - GENETIC ALGORITHM 

NUM_CITIES = 15
np.random.seed(42)
city_coords = np.random.rand(NUM_CITIES, 2) * 100 
city_names = [f"Kota {i+1}" for i in range(NUM_CITIES)]

dist_matrix = np.zeros((NUM_CITIES, NUM_CITIES))
for i in range(NUM_CITIES):
    for j in range(NUM_CITIES):
        if i != j:
            dist_matrix[i][j] = np.linalg.norm(city_coords[i] - city_coords[j])

def route_distance(route):
    d = sum(dist_matrix[route[i], route[(i+1)%len(route)]] for i in range(len(route)))
    return d

def create_individual(n):
    ind = list(range(n))
    random.shuffle(ind)
    return ind

def initial_population(size, n):
    return [create_individual(n) for _ in range(size)]

def tournament_selection(pop, k=5):
    selected = random.sample(pop, k)
    return min(selected, key=lambda ind: route_distance(ind))

def ordered_crossover(p1, p2):
    size = len(p1)
    a, b = sorted(random.sample(range(size), 2))
    child = [-1]*size
    
    child[a:b+1] = p1[a:b+1]

    p2_idx = 0
    for i in range(size):
        if child[i] == -1:
            while p2[p2_idx] in child:
                p2_idx += 1
            child[i] = p2[p2_idx]
    return child

def swap_mutation(ind):
    idx = range(len(ind))
    i1, i2 = random.sample(idx, 2)
    ind[i1], ind[i2] = ind[i2], ind[i1]
    return ind

@app.route('/run_ga', methods=['POST'])
def run_ga_endpoint():
    try:
        data = request.json
        pop_size = int(data.get('pop_size', 10))
        generations = int(data.get('generations', 10))
        crossover_rate = float(data.get('crossover_rate', 0.8))
        mutation_rate = float(data.get('mutation_rate', 0.1))
        elitism = bool(data.get('elitism', True))
        use_seed = bool(data.get('use_seed', True))
        
        log_data = genetic_algorithm(pop_size, generations, crossover_rate, mutation_rate, elitism, use_seed)
        
        return jsonify({'log': log_data})

    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/run_tsp', methods=['POST'])
def run_tsp_endpoint():
    try:
        data = request.json
        
        pop_size = int(data.get('pop_size', 100))
        generations = int(data.get('generations', 100))
        pc = float(data.get('pc', 0.8))
        pm = float(data.get('pm', 0.2))
        
        random.seed(None) 
        
        # 1. Inisialisasi
        n_cities = len(city_names)
        pop = initial_population(pop_size, n_cities)
        
        # Cari best awal
        best = min(pop, key=lambda ind: route_distance(ind))
        best_dist = route_distance(best)
        
        history = [] 
        
        # 2. Main Loop
        for g in range(generations):
            current_best = min(pop, key=lambda ind: route_distance(ind))
            if route_distance(current_best) < best_dist:
                best = current_best[:]
                best_dist = route_distance(best)
            
            history.append(best_dist)
            
            new_pop = [best[:]] 
            
            while len(new_pop) < pop_size:
                p1 = tournament_selection(pop)
                p2 = tournament_selection(pop)
                
                if random.random() < pc:
                    child = ordered_crossover(p1, p2)
                else:
                    child = p1[:]
                    
                if random.random() < pm:
                    child = swap_mutation(child)
                
                new_pop.append(child)
            
            pop = new_pop

        plt.figure(figsize=(8, 6))
        
        route_indices = best + [best[0]] 
        x_coords = city_coords[route_indices, 0]
        y_coords = city_coords[route_indices, 1]
        
        plt.plot(x_coords, y_coords, 'o-', mfc='r')
        
        for i, txt in enumerate(city_names):
            plt.annotate(txt, (city_coords[i, 0]+1, city_coords[i, 1]+1))
            
        plt.title(f"Rute Terbaik TSP (Jarak: {best_dist:.2f})")
        plt.xlabel("Koordinat X")
        plt.ylabel("Koordinat Y")
        plt.grid(True)
        
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode('utf8')
        plt.close()

        route_names = [city_names[i] for i in best]
        route_str = " -> ".join(route_names + [route_names[0]])

        return jsonify({
            'status': 'success',
            'best_distance': round(best_dist, 2),
            'best_route': route_str,
            'plot_image': f"data:image/png;base64,{plot_url}",
            'history_log': f"Generasi Awal: {history[0]:.2f} -> Generasi Akhir: {history[-1]:.2f}"
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)