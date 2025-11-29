import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt

# ───────────────────────────────────────────────
#   Функція для красивої порівняльної таблиці
# ───────────────────────────────────────────────

def pretty_table(one, avg):
    rows = [
        ("кількість прибулих",          one["total_arrived"],        avg["total_arrived"]),
        ("кількість обслужених",        one["total_served"],         avg["total_served"]),
        ("середня кількість товарів",   one["avg_items"],            avg["avg_items"]),
        ("середній реальний час обсл., хв",
                                       one["avg_real_service_min"], avg["avg_real_service_min"]),
        ("середній час очікування, хв", one["avg_wait_min"],         avg["avg_wait_min"]),
        ("середній час у системі, хв",  one["avg_system_time_min"],  avg["avg_system_time_min"]),
        ("середня довжина черги",       one["avg_queue_length"],     avg["avg_queue_length"]),
        ("максимальна довжина черги",   one["max_queue_length"],     avg["max_queue_length"]),
        ("завантаженість каси",         one["utilization"],          avg["utilization"]),
    ]

    print("\n" + "─" * 80)
    print("          Порівняльна таблиця: 1 прогон vs середнє за 100 прогонів")
    print("─" * 80)
    print(f"{'Показник':40} {'1 прогон':>15} {'середнє за 100':>15}")
    print("─" * 80)
    for name, v1, v_avg in rows:
        print(f"{name:40} {v1:15.2f} {v_avg:15.2f}")
    print("─" * 80)


# ───────────────────────────────────────────────
#                  Клас покупця
# ───────────────────────────────────────────────

class Customer:
    def __init__(self, id_, arrival_time_min, n_items, service_real_time_min):
        self.id = id_
        self.arrival_time_min = arrival_time_min
        self.n_items = n_items
        self.service_real_time_min = service_real_time_min

        self.service_start_min = None
        self.service_end_min = None


# ───────────────────────────────────────────────
#          Модель однієї каси магазину
# ───────────────────────────────────────────────

class SingleCashDeskModel:
    def __init__(self,
                 n_max_items=20,
                 p_item=0.3,
                 a_min_time=0.5,
                 b_per_item=0.1,
                 step_minutes=20,
                 sim_hours=24):

        # параметри моделі
        self.n_max_items = n_max_items
        self.p_item = p_item
        self.a_min_time = a_min_time
        self.b_per_item = b_per_item

        self.step_minutes = step_minutes
        self.sim_minutes = sim_hours * 60

        # стан системи
        self.time = 0
        self.queue = []
        self.server_busy = False
        self.remaining_service_time = 0
        self.current_customer = None

        # статистика
        self.customers_done = []
        self.queue_lengths = []
        self.server_busy_time = 0
        self.total_arrived = 0

        self._next_customer_id = 1

    # λ для Пуассона (середня к-ть клієнтів за 20 хв)
    def get_lambda(self, current_hour):
        if 8 <= current_hour < 10:
            return 2.0      # ранок
        elif 10 <= current_hour < 17:
            return 3.0      # день
        elif 17 <= current_hour < 20:
            return 5.0      # пік
        elif 20 <= current_hour < 23:
            return 2.0      # вечір
        else:
            return 1.0      # ніч

    # генерація нових покупців
    def generate_new_customers(self):
        current_hour = (self.time // 60) % 24
        lam = self.get_lambda(current_hour)

        k_new = np.random.poisson(lam)
        self.total_arrived += k_new

        for _ in range(k_new):
            n_items = np.random.binomial(self.n_max_items, self.p_item)
            if n_items == 0:
                n_items = 1

            service_real_time = self.a_min_time + self.b_per_item * n_items

            cust = Customer(
                id_=self._next_customer_id,
                arrival_time_min=self.time,
                n_items=n_items,
                service_real_time_min=service_real_time
            )
            self._next_customer_id += 1
            self.queue.append(cust)

    # запуск обслуговування
    def start_service_if_possible(self):
        if (not self.server_busy) and self.queue:
            self.current_customer = self.queue.pop(0)
            self.current_customer.service_start_min = self.time

            t_real = self.current_customer.service_real_time_min
            steps_needed = max(1, math.ceil(t_real / self.step_minutes))
            self.remaining_service_time = steps_needed * self.step_minutes
            self.server_busy = True

    # один крок моделі
    def step(self):
        # нові клієнти
        self.generate_new_customers()
        # якщо каса вільна — беремо наступного
        self.start_service_if_possible()

        if self.server_busy:
            self.remaining_service_time -= self.step_minutes
            self.server_busy_time += self.step_minutes

            if self.remaining_service_time <= 0:
                self.current_customer.service_end_min = self.time + self.step_minutes
                self.customers_done.append(self.current_customer)

                self.server_busy = False
                self.current_customer = None
                self.remaining_service_time = 0

        # запис довжини черги
        self.queue_lengths.append(len(self.queue))
        # збільшуємо модельний час
        self.time += self.step_minutes

    # запуск моделі на всю добу
    def run(self):
        while self.time < self.sim_minutes:
            self.step()

    # таблиця клієнтів
    def get_results_dataframe(self):
        rows = []
        for c in self.customers_done:
            if c.service_start_min is None:
                continue
            wait = c.service_start_min - c.arrival_time_min
            system = c.service_end_min - c.arrival_time_min
            rows.append({
                "id": c.id,
                "arrival_time_min": c.arrival_time_min,
                "n_items": c.n_items,
                "service_real_time_min": c.service_real_time_min,
                "service_start_min": c.service_start_min,
                "service_end_min": c.service_end_min,
                "wait_time_min": wait,
                "system_time_min": system
            })
        return pd.DataFrame(rows)

    # підсумкова статистика одного прогона
    def get_summary(self):
        df = self.get_results_dataframe()
        if df.empty:
            return None
        return {
            "total_arrived": self.total_arrived,
            "total_served": len(df),
            "avg_items": df["n_items"].mean(),
            "avg_real_service_min": df["service_real_time_min"].mean(),
            "avg_wait_min": df["wait_time_min"].mean(),
            "avg_system_time_min": df["system_time_min"].mean(),
            "avg_queue_length": float(np.mean(self.queue_lengths)),
            "max_queue_length": int(max(self.queue_lengths)),
            "utilization": self.server_busy_time / self.sim_minutes
        }


# ───────────────────────────────────────────────
#                  Головний блок
# ───────────────────────────────────────────────

if __name__ == "__main__":

    # ---------- 1 ПРОГОН ----------
    model = SingleCashDeskModel()
    model.run()

    df1 = model.get_results_dataframe()
    one_run_stats = model.get_summary()

    # ---------- 100 ПРОГОНІВ ----------
    runs = 100
    records = []

    for run_id in range(1, runs + 1):
        m = SingleCashDeskModel()
        m.run()
        s = m.get_summary()
        if s is None:
            continue
        s_with_run = {"run": run_id}
        s_with_run.update(s)
        records.append(s_with_run)

    df_runs = pd.DataFrame(records)

    # середні значення за 100 прогонів
    avg_stats = df_runs.mean(numeric_only=True).to_dict()

    # красива порівняльна таблиця
    pretty_table(one_run_stats, avg_stats)

    # ───────── ВЕЛИКИЙ АРКУШ ДІАГРАМ (2×3) ─────────
    fig, ax = plt.subplots(2, 3, figsize=(18, 10))

    # (1) Довжина черги за кроками (1 прогон)
    ax[0, 0].plot(model.queue_lengths, color="blue")
    ax[0, 0].set_title("Довжина черги за кроками (1 прогон)")
    ax[0, 0].set_xlabel("Крок (крок = 20 хв)")
    ax[0, 0].set_ylabel("Кількість клієнтів у черзі")

    # (2) Розподіл кількості товарів (1 прогон)
    ax[0, 1].hist(df1["n_items"], bins=10, edgecolor="black")
    ax[0, 1].set_title("Розподіл кількості товарів (1 прогон)")
    ax[0, 1].set_xlabel("Кількість товарів у кошику")
    ax[0, 1].set_ylabel("Кількість клієнтів")

    # (3) Розподіл часу очікування (1 прогон)
    ax[0, 2].hist(df1["wait_time_min"], bins=10, edgecolor="black")
    ax[0, 2].set_title("Розподіл часу очікування (1 прогон)")
    ax[0, 2].set_xlabel("Час очікування, хв")
    ax[0, 2].set_ylabel("Кількість клієнтів")

    # (4) Середній час очікування по прогонах (100 прогонів)
    ax[1, 0].plot(df_runs["run"], df_runs["avg_wait_min"], color="red")
    ax[1, 0].set_title("Середній час очікування по прогонах (100 прогонів)")
    ax[1, 0].set_xlabel("Номер прогона")
    ax[1, 0].set_ylabel("Середній час очікування, хв")

    # (5) Розподіл середньої довжини черги (100 прогонів)
    ax[1, 1].hist(df_runs["avg_queue_length"], bins=10, edgecolor="black")
    ax[1, 1].set_title("Розподіл середньої довжини черги (100 прогонів)")
    ax[1, 1].set_xlabel("Середня довжина черги")
    ax[1, 1].set_ylabel("Кількість прогонів")

    # (6) Розподіл середньої кількості товарів (100 прогонів)
    ax[1, 2].hist(df_runs["avg_items"], bins=10, edgecolor="black")
    ax[1, 2].set_title("Розподіл середньої кількості товарів (100 прогонів)")
    ax[1, 2].set_xlabel("Середня кількість товарів")
    ax[1, 2].set_ylabel("Кількість прогонів")

    plt.tight_layout()
    plt.show()
