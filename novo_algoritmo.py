import numpy as np

def distancia_ponto_reta(pontos, a, b):
    pontos = np.asarray(pontos, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    
    d = b-a #direção da reta base
    v = pontos - a #distancia dos pontos até o inicio da reta (o "a")
    comprimento = np.hypot(d[0], d[1]) # ||d|| tamanho da reta base
    
    if comprimento == 0: # caso onde o ponto a e b são os mesmos, como em contornos fechados. nesse caso, nao da pra traçar reta, daí faz direto a distancia com hypot
        distancias = np.hypot(v[:, 0], v[:, 1])
        indice = int(np.argmax(distancias))
        return indice, float(distancias[indice])
    
    if abs(d[1]) <= abs(d[0]):
        desvio = v[:, 1] - (d[1] / d[0]) * v[:, 0] #y - m * x = altura do ponto - altura da reta no mesmo x
        fator = abs(d[0]) / comprimento #equivalente a cos(teta)
        
    else: # reta em pé
        desvio = v[:, 0] - (d[0] / d[1]) * v[:, 1]
        fator = abs(d[1]) / comprimento #equivalente a sen(teta), como sugeriu ramer no paper
        
    indice = int(np.argmax(np.abs(desvio)))
    distancia = abs(desvio[indice]) * fator
    return indice, float(distancia)


if __name__ == "__main__":
    pass