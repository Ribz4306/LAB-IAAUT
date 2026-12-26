import numpy as np
import matplotlib.pyplot as plt
from funcoes_aux_proj_rl import atribuir_estados


# Devolve uma lista com a sequência de estados de cada gravação dos pacientes indicados
def obter_estados(df, pacientes):
    dados = df[df["Patient_ID"].isin(pacientes)]
    return [atribuir_estados(seq) for seq in dados["Skeleton_Sequence"]]


# Devolve o estado-alvo: centróide com o pulso ativo (marcador 16) mais elevado (é argmin pois o eixo v aponta para baixo)
def encontrar_alvo(centroides_pose):
    v16 = centroides_pose[:, 2 * 16 + 1]
    return int(np.argmin(v16))

# Devolve o estado inicial: o mais frequente entre as primeiras poses das sequências
def encontrar_inicial(estados, K=20):
    primeiras = [z[0] for z in estados]
    return int(np.argmax(np.bincount(primeiras, minlength=K)))

# Funçoes retiradas do Lab 1
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10),      # cara
    (11,12),(11,23),(12,24),(23,24),                              # tronco
    (11,13),(13,15),(15,17),(15,19),(15,21),(17,19),              # braço esquerdo
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),              # braço direito
    (23,25),(25,27),(27,29),(27,31),(29,31),                      # perna esquerda
    (24,26),(26,28),(28,30),(28,32),(30,32),                      # perna direita
]

def draw_pose(ax, pose, title):
    p = pose.reshape(33, 2)                  # 33 marcadores × (u, v)
    for a, b in CONNECTIONS:
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], 'b-')
    ax.scatter(p[:, 0], p[:, 1], c='red', s=15, zorder=3)
    ax.invert_yaxis()
    ax.set_aspect('equal')
    ax.set_title(title)

# Desenha numa grelha os centróides dos estados indicados, destacando g e s0
def mostrar_estados(estados, centroides_pose, g, s0, colunas=5):
    linhas = int(np.ceil(len(estados) / colunas))
    fig, axs = plt.subplots(linhas, colunas, figsize=(2.4 * colunas, 3.4 * linhas), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, s in zip(axs.flat, estados):
        nome = {g: f"{s} (alvo g)", s0: f"{s} (inicial s0)"}.get(s, str(s))
        draw_pose(ax, centroides_pose[s], nome)
        ax.set_xlim(-0.9, 0.9)
        ax.set_ylim(1.7, -1.5)
        ax.title.set_color({g: "green", s0: "darkorange"}.get(s, "black"))
        pulso = centroides_pose[s].reshape(33, 2)[16]
        ax.scatter(*pulso, c="lime", s=60, edgecolors="black", zorder=4)
    plt.tight_layout()
    plt.show()

# Conta as transições entre poses consecutivas, sequência a sequência
def contar_transicoes(estados, K=20):
    C = np.zeros((K, K))
    for z in estados:
        for t in range(len(z) - 1):
            C[z[t], z[t + 1]] += 1
    return C

# Converte contagens em probabilidades; estados sem saídas ficam em si próprios
def calcular_Pemp(C):
    Pemp = np.eye(len(C))
    somas = C.sum(axis=1)
    com_saidas = somas > 0
    Pemp[com_saidas] = C[com_saidas] / somas[com_saidas, None]
    return Pemp

# Fração média das três compensações anotadas nas sequências a que pertencem as poses de cada estado
def fracao_compensacao(df, pacientes, estados, K=20):
    dados = df[df["Patient_ID"].isin(pacientes)]
    tipos = ["Compensação_Ombro", "Compensação_Tronco", "Compensação_Cabeça"]
    media_seq = dados[tipos].mean(axis=1).to_numpy()
    comp_pose = np.concatenate([np.full(len(z), m) for z, m in zip(estados, media_seq)])
    todos = np.concatenate(estados)
    return np.array([comp_pose[todos == s].mean() for s in range(K)])