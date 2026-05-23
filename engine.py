import json
import math
import os
import random
import sys
from collections import defaultdict
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

#  CẤU HÌNH
INPUT_JSON  = "ai/input.json"
OUTPUT_JSON = "ai/output.json"

# GA
POP_SIZE       = 200      # kích thước quần thể
GENERATIONS    = 500      # số thế hệ
ELITE_SIZE     = 10       # số cá thể tốt nhất giữ nguyên (elitism)
TOURNAMENT_K   = 5        # số cá thể tham gia mỗi tournament
MUTATION_RATE  = 0.12     # xác suất đột biến mỗi gene (ca)
CROSSOVER_RATE = 0.85     # xác suất lai ghép

# Trọng số penalty mềm
W_FAIRNESS  = 10.0   # trọng số lệch chuẩn số ca
W_REST      = 15.0   # trọng số vi phạm giờ nghỉ

#  ĐỌC DỮ LIỆU
def load_input(path: str) -> dict:
    if not os.path.exists(path):
        print(f"[ERROR] Không tìm thấy file: {os.path.abspath(path)}", flush=True)
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    print(f"[INFO] Đọc xong {path} – schedule_id={data['schedule_id']}", flush=True)
    return data

def build_structures(data: dict):
    best: Dict[Tuple[str, str], dict] = {}
    emp_names: Dict[int, str] = {}

    for sh in data["shifts"]:
        key = (sh["work_date"], sh["shift_type"])
        avail = sh.get("available_employees", [])

        for e in avail:
            emp_names[e["employee_id"]] = e["full_name"]

        existing = best.get(key)
        if existing is None:
            best[key] = sh
        else:
            if len(avail) > len(existing.get("available_employees", [])):
                best[key] = sh

    shifts = list(best.values())
    shifts.sort(key=lambda s: (s["work_date"], s["shift_type"]))

    avail_map: Dict[int, List[int]] = {
        sh["shift_id"]: [e["employee_id"] for e in sh.get("available_employees", [])]
        for sh in shifts
    }

    date_shifts: Dict[Tuple[str, str], int] = {
        (sh["work_date"], sh["shift_type"]): sh["shift_id"]
        for sh in shifts
    }

    print(f"[INFO] Tổng ca hợp lệ: {len(shifts)}", flush=True)
    print(f"[INFO] Tổng nhân viên:  {len(emp_names)}", flush=True)
    return shifts, avail_map, emp_names, date_shifts

#  HÀM ĐÁNH GIÁ (FITNESS)

def evaluate(
    individual: Dict[int, Optional[int]],
    avail_map:  Dict[int, List[int]],
    date_shifts: Dict[Tuple[str, str], int],
) -> float:
    """
    Trả về tổng điểm phạt. Phạt thấp = tốt hơn.
    Hard constraint vi phạm → cộng penalty rất lớn (1 000 000).
    """
    penalty = 0.0
    HARD_PENALTY = 1_000_000

    # Nhân viên phải thuộc danh sách đăng ký
    for sid, eid in individual.items():
        if eid is None:
            continue
        if eid not in avail_map.get(sid, []):
            penalty += HARD_PENALTY

    # Không sáng + chiều cùng ngày
    # Gom theo ngày
    by_date: Dict[str, Dict[str, Optional[int]]] = defaultdict(dict)
    for (date, stype), sid in date_shifts.items():
        by_date[date][stype] = individual.get(sid)

    for date, type_map in by_date.items():
        m = type_map.get("MORNING")
        a = type_map.get("AFTERNOON")
        if m is not None and a is not None and m == a:
            penalty += HARD_PENALTY

    # Fairness – độ lệch chuẩn số ca mỗi nhân viên ─
    count: Dict[int, int] = defaultdict(int)
    for eid in individual.values():
        if eid is not None:
            count[eid] += 1

    if count:
        vals = list(count.values())
        mean = sum(vals) / len(vals)
        variance = sum((v - mean) ** 2 for v in vals) / len(vals)
        std_dev = math.sqrt(variance)
        penalty += W_FAIRNESS * std_dev

    # Rest gap – chiều D → sáng D+1 
    dates = sorted({d for (d, _) in date_shifts.keys()})
    date_index = {d: i for i, d in enumerate(dates)}

    for (date, stype), sid in date_shifts.items():
        if stype != "AFTERNOON":
            continue
        eid_eve = individual.get(sid)
        if eid_eve is None:
            continue
        # Tìm ngày kế tiếp
        idx = date_index[date]
        if idx + 1 >= len(dates):
            continue
        next_date = dates[idx + 1]
        next_sid = date_shifts.get((next_date, "MORNING"))
        if next_sid is None:
            continue
        eid_morn = individual.get(next_sid)
        if eid_morn is not None and eid_morn == eid_eve:
            penalty += W_REST

    # Mỗi ca được xếp nhân viên
    assigned = sum(1 for v in individual.values() if v is not None)
    penalty -= assigned * 0.1  

    return penalty


#  KHỞI TẠO QUẦN THỂ
def random_individual(avail_map: Dict[int, List[int]]) -> Dict[int, Optional[int]]:
    """Tạo một cá thể ngẫu nhiên, mỗi ca random chọn 1 nhân viên hợp lệ."""
    ind: Dict[int, Optional[int]] = {}
    for sid, employees in avail_map.items():
        ind[sid] = random.choice(employees) if employees else None
    return ind

def init_population(size: int, avail_map: Dict[int, List[int]]) -> List[Dict]:
    return [random_individual(avail_map) for _ in range(size)]

#  TOÁN TỬ GA
def tournament_select(
    pop: List[Dict],
    fitnesses: List[float],
    k: int = TOURNAMENT_K,
) -> Dict:
    """Chọn k cá thể ngẫu nhiên, trả về cá thể tốt nhất (phạt thấp nhất)."""
    indices = random.sample(range(len(pop)), k)
    best_i  = min(indices, key=lambda i: fitnesses[i])
    return deepcopy(pop[best_i])

def crossover(parent1: Dict, parent2: Dict, rate: float = CROSSOVER_RATE) -> Tuple[Dict, Dict]:
    """Uniform crossover theo từng ca (gene = shift_id)."""
    if random.random() > rate:
        return deepcopy(parent1), deepcopy(parent2)

    child1, child2 = {}, {}
    for sid in parent1:
        if random.random() < 0.5:
            child1[sid] = parent1[sid]
            child2[sid] = parent2[sid]
        else:
            child1[sid] = parent2[sid]
            child2[sid] = parent1[sid]
    return child1, child2

def mutate(individual: Dict, avail_map: Dict[int, List[int]], rate: float = MUTATION_RATE) -> Dict:
    """Với mỗi ca, xác suất `rate` thì random gán lại nhân viên hợp lệ."""
    for sid in individual:
        if random.random() < rate:
            employees = avail_map.get(sid, [])
            individual[sid] = random.choice(employees) if employees else None
    return individual

#  LOCAL SEARCH
def local_search(
    individual: Dict[int, Optional[int]],
    avail_map:  Dict[int, List[int]],
    date_shifts: Dict[Tuple[str, str], int],
    iterations: int = 200,
) -> Dict:
    
    best     = deepcopy(individual)
    best_fit = evaluate(best, avail_map, date_shifts)
    shift_ids = list(avail_map.keys())

    for _ in range(iterations):
        sid       = random.choice(shift_ids)
        employees = avail_map.get(sid, [])
        if not employees:
            continue

        candidate          = deepcopy(best)
        candidate[sid]     = random.choice(employees)
        candidate_fit      = evaluate(candidate, avail_map, date_shifts)

        if candidate_fit < best_fit:
            best     = candidate
            best_fit = candidate_fit

    return best

#  VÒNG LẶP GA CHÍNH
def run_ga(
    avail_map:   Dict[int, List[int]],
    date_shifts: Dict[Tuple[str, str], int],
) -> Dict[int, Optional[int]]:

    print(f"[GA] Khởi tạo quần thể {POP_SIZE} cá thể...", flush=True)
    population = init_population(POP_SIZE, avail_map)
    fitnesses  = [evaluate(ind, avail_map, date_shifts) for ind in population]

    best_ind = deepcopy(population[0])
    best_fit = fitnesses[0]

    log_interval = max(1, GENERATIONS // 10)

    for gen in range(1, GENERATIONS + 1):
        # Sắp xếp để lấy elite
        sorted_pairs = sorted(zip(fitnesses, population), key=lambda x: x[0])
        elites = [deepcopy(ind) for _, ind in sorted_pairs[:ELITE_SIZE]]

        # Cập nhật best toàn cục
        if sorted_pairs[0][0] < best_fit:
            best_fit = sorted_pairs[0][0]
            best_ind = deepcopy(sorted_pairs[0][1])

        if gen % log_interval == 0 or gen == 1:
            print(f"[GA] Thế hệ {gen:4d}/{GENERATIONS} | best penalty = {best_fit:.2f}", flush=True)

        # Tạo thế hệ mới
        new_pop = elites[:]
        while len(new_pop) < POP_SIZE:
            p1 = tournament_select(population, fitnesses)
            p2 = tournament_select(population, fitnesses)
            c1, c2 = crossover(p1, p2)
            mutate(c1, avail_map)
            mutate(c2, avail_map)
            new_pop.append(c1)
            if len(new_pop) < POP_SIZE:
                new_pop.append(c2)

        population = new_pop
        fitnesses  = [evaluate(ind, avail_map, date_shifts) for ind in population]

    print(f"[GA] Hoàn thành. Penalty tốt nhất = {best_fit:.2f}", flush=True)
    return best_ind


#  XUẤT KẾT QUẢ
def build_output(
    schedule_id: int,
    best:        Dict[int, Optional[int]],
    date_shifts: Dict[Tuple[str, str], int],
    emp_names:   Dict[int, str],
) -> dict:
    
    dates = sorted({d for (d, _) in date_shifts.keys()})
    assignments = []

    for date in dates:
        morning_sid   = date_shifts.get((date, "MORNING"))
        afternoon_sid = date_shifts.get((date, "AFTERNOON"))

        morning_eid   = best.get(morning_sid)   if morning_sid   else None
        afternoon_eid = best.get(afternoon_sid) if afternoon_sid else None

        assignments.append({
            "work_date":  date,
            "morning":    emp_names.get(morning_eid)   if morning_eid   else None,
            "afternoon":  emp_names.get(afternoon_eid) if afternoon_eid else None,
        })

    return {"schedule_id": schedule_id, "assignments": assignments}


def save_output(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Đã ghi kết quả → {os.path.abspath(path)}", flush=True)


def print_summary(output: dict, emp_names: Dict[int, str], best: Dict, date_shifts: Dict) -> None:
    print("\n[RESULT] ──────────────────────────────────────", flush=True)
    print(f"{'Ngày':<14} {'Ca Sáng':<22} {'Ca Chiều':<22}", flush=True)
    print("─" * 60, flush=True)
    for row in output["assignments"]:
        morning   = row["morning"]   or "— trống —"
        afternoon = row["afternoon"] or "— trống —"
        print(f"{row['work_date']:<14} {morning:<22} {afternoon:<22}", flush=True)

    # Thống kê số ca mỗi nhân viên
    count: Dict[int, int] = defaultdict(int)
    for eid in best.values():
        if eid is not None:
            count[eid] += 1

    print("\n[STATS] Số ca mỗi nhân viên:", flush=True)
    for eid, cnt in sorted(count.items(), key=lambda x: -x[1]):
        print(f"  {emp_names.get(eid, str(eid)):<25} {cnt} ca", flush=True)

    total_shifts   = len(best)
    assigned_count = sum(1 for v in best.values() if v is not None)
    print(f"\n[STATS] Tổng ca: {total_shifts} | Đã phân: {assigned_count} | Trống: {total_shifts - assigned_count}", flush=True)
    print("[RESULT] ──────────────────────────────────────\n", flush=True)


#  MAIN
def main():
    random.seed()

    print("[INFO] ═══ Shift Scheduler AI (Genetic Algorithm) ═══", flush=True)

    # Đọc dữ liệu
    data = load_input(INPUT_JSON)
    shifts, avail_map, emp_names, date_shifts = build_structures(data)

    if not shifts:
        print("[WARN] Không có ca nào để phân. Ghi output rỗng.", flush=True)
        save_output(OUTPUT_JSON, {"schedule_id": data["schedule_id"], "assignments": []})
        sys.exit(0)

    # Chạy GA
    best_individual = run_ga(avail_map, date_shifts)

    # Local search tinh chỉnh
    print("[INFO] Chạy local search tinh chỉnh...", flush=True)
    best_individual = local_search(best_individual, avail_map, date_shifts, iterations=500)
    final_penalty   = evaluate(best_individual, avail_map, date_shifts)
    print(f"[INFO] Penalty sau local search = {final_penalty:.2f}", flush=True)

    # Xuất kết quả
    output = build_output(data["schedule_id"], best_individual, date_shifts, emp_names)
    print_summary(output, emp_names, best_individual, date_shifts)
    save_output(OUTPUT_JSON, output)

    print("[INFO] ═══ Hoàn thành ═══", flush=True)
    sys.exit(0)

if __name__ == "__main__":
    main()