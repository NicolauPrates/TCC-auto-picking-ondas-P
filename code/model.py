"""
model.py
========
Arquitetura CNN 1-D para regressão do tempo de chegada da onda P (auto-picking)
em traços acústicos amostrados a 10 MHz.

--------------------------------------------------------------------------------
1. POR QUE UMA CNN 1-D (E NÃO UMA MLP OU UMA RNN)
--------------------------------------------------------------------------------
A assinatura da primeira chegada é um padrão LOCAL e ESTACIONÁRIO: uma transição
abrupta de um regime de ruído de baixa amplitude para um wavelet coerente. Esse
padrão é o mesmo independentemente de onde ocorre no traço. Convoluções 1-D com
pesos compartilhados são o viés indutivo exato para isso — a rede aprende UM
detector de onset e o desliza por todo o traço, em vez de aprender um detector
independente para cada uma das 2500 posições (o que uma MLP faria, com um custo
de parâmetros absurdo e sem generalizar para picks em posições pouco vistas).

RNN/LSTM foram descartadas: 2500 passos de tempo tornam o backprop sequencial
lento, e não há dependência de longo alcance real a modelar — o onset é decidido
por uma vizinhança de poucos microssegundos.

--------------------------------------------------------------------------------
2. A DECISÃO MAIS IMPORTANTE: NÃO USAR GLOBAL AVERAGE POOLING
--------------------------------------------------------------------------------
A receita padrão de CNNs de classificação termina em GlobalAveragePooling, que é
deliberadamente INVARIANTE À TRANSLAÇÃO ("existe um gato na imagem?"). Aqui a
pergunta é o oposto: "EM QUE INSTANTE está o onset?" — uma tarefa de
LOCALIZAÇÃO, que exige EQUIvariância, não INvariância. Um GAP colapsaria o eixo
temporal e destruiria justamente a informação que queremos regredir.

Por isso o encoder preserva o eixo temporal até o fim e o head usa Flatten: cada
unidade do vetor achatado está ancorada a uma posição temporal específica, e a
camada densa aprende a ler essa "linha do tempo de ativações". O bottleneck 1x1
antes do Flatten mantém esse vetor (e a contagem de parâmetros) sob controle.

--------------------------------------------------------------------------------
3. HIPERPARÂMETROS — JUSTIFICATIVA
--------------------------------------------------------------------------------
* Kernels decrescentes (9 -> 7 -> 5 -> 3)
  Em 10 MHz, um wavelet ultrassônico de ~0.5-1 MHz tem período de 10-20
  amostras. Um kernel de 9 amostras (0.9 us) na primeira camada cobre cerca de
  meio ciclo — o suficiente para resolver o primeiro semi-ciclo, que é o que
  define o onset, sem borrá-lo. Camadas profundas operam sobre um sinal já
  decimado, onde cada amostra representa mais tempo físico; kernels pequenos ali
  já cobrem um campo receptivo amplo, então aumentá-los só gastaria parâmetros.

* Filtros crescentes (16 -> 32 -> 64 -> 128)
  Compensa a redução da resolução temporal com aumento da resolução de
  "vocabulário": poucas primitivas de baixo nível (bordas, semi-ciclos) na
  entrada, muitas combinações abstratas (formas de wavelet, contrastes
  ruído/sinal) no topo. Regra prática de dobrar os canais a cada decimação
  mantendo o custo por camada aproximadamente constante.

* Dois Conv por bloco antes do pooling
  Dois kernels 9 empilhados dão campo receptivo de 17 amostras com menos
  parâmetros e uma não-linearidade a mais do que um único kernel 17 (argumento
  clássico do VGG). Mais capacidade de discriminação por parâmetro gasto.

* MaxPooling (e não convolução com stride)
  O max é literalmente um detector de energia local: "o padrão de onset apareceu
  em algum ponto desta janela?". Isso espelha o que os pickers clássicos
  (STA/LTA, Akaike/AIC) computam — razões de energia em janelas deslizantes.
  Decimação total de 64x: a saída final tem 39 posições, cada uma cobrindo
  6.4 us. Isso NÃO limita a precisão a 6.4 us: a posição sub-bin fica codificada
  no padrão de ativação através dos 64 canais, e a camada densa a decodifica —
  é o mesmo mecanismo pelo qual detectores de objetos regridem caixas com
  precisão sub-célula.

* ReLU
  Além do custo baixo e da ausência de saturação de gradiente, a retificação de
  meia-onda seguida de max-pooling é uma aproximação direta de um DETECTOR DE
  ENVELOPE — exatamente a operação que um geofísico aplicaria à mão para
  realçar a chegada de energia. O viés indutivo casa com o domínio.

* BatchNormalization após o Conv e ANTES da ativação
  Traços acústicos têm grande faixa dinâmica e SNR variável entre aquisições.
  Mesmo com normalização por traço na entrada, as estatísticas das ativações
  internas derivam entre camadas. A BN recentra/reescala cada mapa de ativação,
  o que (i) permite learning rate maior sem divergir, (ii) reduz a sensibilidade
  à inicialização e (iii) já fornece uma regularização estocástica leve, via
  ruído das estatísticas de mini-batch. Como a BN aprende o termo de
  deslocamento (beta), o `use_bias=False` nas convoluções evita um parâmetro
  redundante.

* Dropout SOMENTE no head denso (0.30 / 0.20), nunca nos blocos convolucionais
  Dropout espacial em camadas de convolução apaga posições temporais inteiras,
  o que em uma tarefa de LOCALIZAÇÃO equivale a apagar a evidência do onset —
  costuma degradar a precisão. Nos blocos conv a regularização fica a cargo da
  BN, do compartilhamento de pesos e da augmentação por deslocamento temporal.
  O head denso é onde a maior parte dos parâmetros está concentrada (e portanto
  onde o overfitting mora), então é lá que o dropout atua.

* Saída: 1 neurônio, ativação LINEAR
  Regressão de valor contínuo e sem limites rígidos. Qualquer saturação
  (sigmoid/tanh) achataria os gradientes justamente na cauda da distribuição de
  picks (que vai de -48.5 a +135.2 us) e enviesaria as previsões extremas.
"""

from __future__ import annotations

import keras
from keras import layers

from data_loader import N_SAMPLES


# --------------------------------------------------------------------------- #
# Blocos
# --------------------------------------------------------------------------- #
def _conv_block(x, filters: int, kernel_size: int, pool: int, name: str):
    """Conv -> BN -> ReLU  (x2)  ->  MaxPool.

    `padding='same'` mantém o comprimento previsível ao longo da pilha, de modo
    que a decimação total seja exatamente o produto dos pools — importante para
    o cálculo do campo receptivo e do tamanho do head.
    """
    for i in (1, 2):
        x = layers.Conv1D(
            filters,
            kernel_size,
            padding="same",
            use_bias=False,          # redundante com o beta da BatchNorm
            kernel_initializer="he_normal",   # pareado com ReLU
            name=f"{name}_conv{i}",
        )(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i}")(x)
    return layers.MaxPooling1D(pool, name=f"{name}_pool")(x)


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
def build_model(
    input_length: int = N_SAMPLES,
    width: float = 1.0,
    dropout_conv_head: float = 0.30,
    dropout_dense: float = 0.20,
    dense_units: int = 128,
    bottleneck_filters: int = 64,
    name: str = "PPicker1D",
) -> keras.Model:
    """Constrói a CNN 1-D de auto-picking.

    Parameters
    ----------
    input_length : int
        Número de amostras por traço (2500 no dataset atual).
    width : float
        Multiplicador global do número de filtros. Serve para estudo de ablação
        (0.5 = modelo mais enxuto, 2.0 = mais capacidade) sem reescrever a
        arquitetura.
    dropout_conv_head, dropout_dense : float
        Taxas de dropout no head. A primeira é maior porque atua sobre o vetor
        achatado, de dimensionalidade muito superior.
    bottleneck_filters : int
        Convolução 1x1 aplicada antes do Flatten. Reduz a dimensão de canais
        (128 -> 64) e, com isso, o tamanho do vetor achatado e o custo da camada
        densa — pela metade — sem mexer na resolução temporal.

    Returns
    -------
    keras.Model
        Modelo não compilado. Entrada (batch, input_length, 1); saída
        (batch, 1) com o tempo de chegada em microssegundos.
    """
    w = lambda f: max(8, int(round(f * width)))  # noqa: E731

    inp = layers.Input(shape=(input_length, 1), name="waveform")

    # Encoder — decimação total 4*4*2*2 = 64x
    x = _conv_block(inp, w(16), 9, 4, "block1")   # 2500 -> 625
    x = _conv_block(x,   w(32), 7, 4, "block2")   #  625 -> 156
    x = _conv_block(x,   w(64), 5, 2, "block3")   #  156 ->  78
    x = _conv_block(x,   w(128), 3, 2, "block4")  #   78 ->  39

    # Bottleneck de canais (1x1): comprime a profundidade, preserva o tempo
    x = layers.Conv1D(
        w(bottleneck_filters), 1, padding="same", use_bias=False,
        kernel_initializer="he_normal", name="bottleneck_conv",
    )(x)
    x = layers.BatchNormalization(name="bottleneck_bn")(x)
    x = layers.Activation("relu", name="bottleneck_relu")(x)

    # Head de LOCALIZAÇÃO — Flatten preserva a âncora temporal (ver docstring)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(dropout_conv_head, name="drop1")(x)
    x = layers.Dense(dense_units, activation="relu",
                     kernel_initializer="he_normal", name="dense1")(x)
    x = layers.Dropout(dropout_dense, name="drop2")(x)
    out = layers.Dense(1, activation="linear", name="p_arrival_us")(x)

    return keras.Model(inp, out, name=name)


# --------------------------------------------------------------------------- #
# Função de perda
# --------------------------------------------------------------------------- #
@keras.saving.register_keras_serializable(package="tcc")
class HuberUs(keras.losses.Loss):
    """Huber loss com `delta` expresso em microssegundos.

    POR QUE NÃO USAR `keras.losses.Huber` DIRETAMENTE
    -------------------------------------------------
    Em Keras 3.10, `keras.losses.Huber.get_config()` devolve apenas
    `{'name', 'reduction'}` — o parâmetro `delta` NÃO é serializado (ele fica
    capturado dentro do wrapper da função). Consequência prática: ao recarregar
    um checkpoint com `keras.models.load_model()`, o delta volta silenciosamente
    para o padrão 1.0, e não para o 2.0 usado no treino. O modelo continua
    funcionando e nenhum aviso é emitido — só o valor da `loss` reportada muda,
    o que é fácil de não perceber e faria a métrica do TCC ficar inconsistente
    entre a sessão de treino e a de avaliação.

    Esta implementação declara `delta` em `get_config()`, de modo que o
    round-trip save/load preserva a definição da perda. Numericamente idêntica
    à Huber canônica:

        L(e) = 0.5 * e^2                    , se |e| <= delta
        L(e) = delta * (|e| - 0.5 * delta)  , caso contrário
    """

    def __init__(self, delta: float = 2.0, name: str = "huber_us", **kwargs):
        super().__init__(name=name, **kwargs)
        self.delta = float(delta)

    def call(self, y_true, y_pred):
        err = y_pred - y_true
        abs_err = keras.ops.abs(err)
        d = self.delta
        return keras.ops.where(
            abs_err <= d,
            0.5 * keras.ops.square(err),
            d * (abs_err - 0.5 * d),
        )

    def get_config(self):
        return {**super().get_config(), "delta": self.delta}


# --------------------------------------------------------------------------- #
# Métricas de domínio
# --------------------------------------------------------------------------- #
@keras.saving.register_keras_serializable(package="tcc")
class PickAccuracy(keras.metrics.Metric):
    """Fração de picks com erro absoluto abaixo de `tolerance_us`.

    MAE sozinho esconde o comportamento da cauda: um MAE de 1.0 us pode vir de
    "todos os traços erram 1 us" ou de "95% acertam em 0.2 us e 5% erram 15 us".
    São diagnósticos completamente diferentes. Esta métrica responde a pergunta
    que interessa na prática: em que fração dos traços o pick automático é
    utilizável sem revisão manual?
    """

    def __init__(self, tolerance_us: float = 1.0, name: str | None = None, **kwargs):
        super().__init__(name=name or f"acc_{tolerance_us:g}us".replace(".", "p"),
                         **kwargs)
        self.tolerance_us = float(tolerance_us)
        self.hits = self.add_weight(name="hits", initializer="zeros")
        self.total = self.add_weight(name="total", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        err = keras.ops.abs(keras.ops.squeeze(y_pred, -1)
                            - keras.ops.squeeze(y_true, -1))
        ok = keras.ops.cast(err <= self.tolerance_us, "float32")
        self.hits.assign_add(keras.ops.sum(ok))
        self.total.assign_add(keras.ops.cast(keras.ops.size(ok), "float32"))

    def result(self):
        return self.hits / keras.ops.maximum(self.total, 1.0)

    def reset_state(self):
        self.hits.assign(0.0)
        self.total.assign(0.0)

    def get_config(self):
        return {**super().get_config(), "tolerance_us": self.tolerance_us}


def default_metrics() -> list:
    """MAE e RMSE em microssegundos + taxas de acerto a 0.5 / 1 / 2 us."""
    return [
        keras.metrics.MeanAbsoluteError(name="mae_us"),
        keras.metrics.RootMeanSquaredError(name="rmse_us"),
        PickAccuracy(0.5),
        PickAccuracy(1.0),
        PickAccuracy(2.0),
    ]


def compile_model(
    model: keras.Model,
    learning_rate: float = 1e-3,
    huber_delta: float = 2.0,
    clipnorm: float = 1.0,
) -> keras.Model:
    """Compila com Huber + Adam.

    LOSS — Huber(delta=2.0 us)
        Os rótulos vêm de picking MANUAL sobre ~49k traços; erros grosseiros de
        anotação são inevitáveis, e a distribuição é de cauda pesada (98% dos
        picks estão em [-14, +14] us, mas há valores até +135 us). Sob MSE, o
        gradiente cresce linearmente com o erro, de modo que um punhado de
        outliers domina a atualização dos pesos e puxa o modelo para longe do
        regime de precisão. A Huber é quadrática para |erro| < delta — mantendo
        a sensibilidade fina sub-microssegundo, que é onde a tarefa realmente se
        decide — e linear acima disso, limitando a influência de cada outlier.
        Com o alvo em microssegundos, delta = 2.0 tem leitura física direta:
        "acima de 2 us eu trato o exemplo como suspeito de erro de rotulagem".
        (MAE puro seria robusto demais: gradiente de magnitude constante perto do
        zero atrapalha a convergência fina.)

    OTIMIZADOR — Adam, lr=1e-3
        As taxas de aprendizado por parâmetro do Adam lidam bem com o forte
        desbalanceamento de escala de gradiente entre os blocos convolucionais
        rasos e o head denso. 1e-3 é o padrão seguro com BatchNorm; o decaimento
        fica a cargo do ReduceLROnPlateau (ver notebook), preferível a um
        agendamento fixo por não exigir conhecer a duração do treino de antemão.

    clipnorm=1.0
        Salvaguarda barata: um batch com um outlier extremo pode gerar um
        gradiente enorme e desestabilizar as estatísticas da BN.
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate,
                                        clipnorm=clipnorm),
        loss=HuberUs(delta=huber_delta),   # ver docstring de HuberUs
        metrics=default_metrics(),
    )
    return model


if __name__ == "__main__":
    m = compile_model(build_model())
    m.summary()
    print(f"\nTotal de parâmetros: {m.count_params():,}")
