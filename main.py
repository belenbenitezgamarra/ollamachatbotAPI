import time
import psutil
import csv
import streamlit as st 
import threading
import queue
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from business_info import info 

# ====== FUNÇÃO PARA CONTAR TOKENS (aproximação sem tiktoken) ======
def contar_tokens(texto):
    if not isinstance(texto, str):
        texto = str(texto)
    return len(texto.split())  # conta palavras como proxy de tokens

# ====== CONFIGURAÇÃO CSV ======
CSV_FILE = "metricas_chatbot.csv"
try:
    open(CSV_FILE, "x").write(
        "timestamp,latencia_s,tokens_entrada,tokens_saida,throughput_tps,requisicoes_por_seg,"
        "cpu_proc_pico,mem_proc_pico,gpu_pico,gpu_memoria_pico\n"
    )
except FileExistsError:
    pass

st.title("Asistente Virtual")

# ====== INICIALIZAR ESTADO ======
if "messages" not in st.session_state:
    st.session_state.messages = []

if "first_message" not in st.session_state:
    st.session_state.first_message = True

if "context" not in st.session_state:
    st.session_state.context = ""

# Mostrar mensajes anteriores
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Mensaje de bienvenida
if st.session_state.first_message:
    welcome_message = "Hola, ¿cómo puedo ayudarte?"
    with st.chat_message("assistant"):
        st.markdown(welcome_message)
    st.session_state.messages.append({"role": "assistant", "content": welcome_message})
    st.session_state.first_message = False

# Inicializar el modelo y el chain solo una vez
if "chain" not in st.session_state:
    template = """
    Answer the question below in Spanish.

    Here is business of the conversation:
    {business_info}

    {context}

    Question: {question}

    Answer:
    """
    model = OllamaLLM(model="llama3.1:8b")
    prompt = ChatPromptTemplate.from_template(template)
    st.session_state.chain = prompt | model

# ====== MONITORAR CPU/GPU EM TEMPO REAL ======
def monitorar(intervalo, fila, parar_evento):
    processo = psutil.Process()
    while not parar_evento.is_set():
        dados = {
            "cpu_proc": processo.cpu_percent(interval=None),
            "mem_proc": processo.memory_info().rss / (1024 * 1024),  # MB
        }
        if 'pynvml' in globals():
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            dados["gpu_util"] = util.gpu
            dados["gpu_mem"] = mem.used / (1024 * 1024)
        fila.put(dados)
        time.sleep(intervalo)

# ====== FUNÇÃO PARA COLETAR MÉTRICAS ======
def medir_metricas(user_input):
    tokens_entrada = contar_tokens(user_input)

    # iniciar monitor paralelo
    fila = queue.Queue()
    parar_evento = threading.Event()
    monitor_thread = threading.Thread(target=monitorar, args=(0.2, fila, parar_evento))
    monitor_thread.start()

    inicio = time.perf_counter()
    result = st.session_state.chain.invoke({
        "business_info": info,
        "context": st.session_state.context,
        "question": user_input
    })
    fim = time.perf_counter()

    # parar monitor
    parar_evento.set()
    monitor_thread.join()

    # coletar amostras
    amostras = []
    while not fila.empty():
        amostras.append(fila.get())

    # garantir texto
    result_text = str(result) if not isinstance(result, str) else result
    tokens_saida = contar_tokens(result_text)

    # métricas agregadas
    max_cpu_proc = max((a["cpu_proc"] for a in amostras), default=0)
    max_mem_proc = max((a["mem_proc"] for a in amostras), default=0)
    max_gpu = max((a.get("gpu_util", 0) for a in amostras), default=0)
    max_gpu_mem = max((a.get("gpu_mem", 0) for a in amostras), default=0)

    latencia = fim - inicio
    throughput = tokens_saida / latencia if latencia > 0 else 0
    requisicoes_por_seg = 1 / latencia if latencia > 0 else 0

    # Salvar no CSV
    with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"),
            round(latencia, 3),
            tokens_entrada,
            tokens_saida,
            round(throughput, 2),
            round(requisicoes_por_seg, 2),
            round(max_cpu_proc, 1),
            round(max_mem_proc, 1),
            round(max_gpu, 1) if 'pynvml' in globals() else "",
            round(max_gpu_mem, 1) if 'pynvml' in globals() else ""
        ])

    return result_text, {
        "latencia_s": round(latencia, 3),
        "tokens_entrada": tokens_entrada,
        "tokens_saida": tokens_saida,
        "throughput_tps": round(throughput, 2),
        "requisicoes_por_seg": round(requisicoes_por_seg, 2),
        "cpu_proc_pico": round(max_cpu_proc, 1),
        "mem_proc_pico_MB": round(max_mem_proc, 1),
        "gpu_pico_%": round(max_gpu, 1) if 'pynvml' in globals() else "N/A",
        "gpu_mem_pico_MB": round(max_gpu_mem, 1) if 'pynvml' in globals() else "N/A"
    }

# ====== ENTRADA DO USUÁRIO ======
if user_input := st.chat_input("¿Cómo puedo ayudarte?"):
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("Generando respuesta..."):
            result, metricas = medir_metricas(user_input)
            st.markdown(result)

    st.session_state.messages.append({"role": "assistant", "content": result})

    # Actualizar contexto
    st.session_state.context += f"You: {user_input}\nBot: {result}\n"