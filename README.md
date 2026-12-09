# datasheet-ds

Buscador y comparador **determinista** de datasheets PDF para el T-1000.

No usa ningún LLM generativo → **no alucina**. Extrae el texto con `pdftotext` y
recupera los **pasajes reales** por similitud de embeddings (`nomic-embed-text`,
768d). Cada resultado trae **archivo + página**. Mismo query → mismo resultado.

> Nace de la lección de `llm-gpu-vulkan`: para DATOS exactos, código determinista
> (como `causa` o `pdp-llm`), no un LLM chico. Acá el "modelo" solo embebe para
> **buscar**, nunca para redactar la respuesta.

## Por qué no revienta (OOM)

El intento viejo (`datasheet-search`) voló por el lmkd: cargaba **bge-m3 (2 GB)**
por GPU indexando muchos PDFs juntos. Acá:
- **nomic-embed (84 MB)** en vez de bge-m3.
- **un PDF por vez**, en **lotes** de 48 pasajes.
- **GPU (Vulkan) por defecto** — seguro porque el modelo es chico; `--cpu` si hace falta.

## Uso

```
ds index <pdf-o-carpeta> [--mod NOMBRE]   # indexa (GPU; --cpu para forzar CPU)
ds buscar "pregunta" [-k 5] [--mod NAME]  # pasajes reales + archivo + página
ds comparar "feature" mod1 mod2 ...       # mejor pasaje de cada módulo, lado a lado
ds list                                   # módulos indexados
ds borrar <mod>                           # saca un módulo del índice
```

Ejemplos:
```
ds index ~/datasheets/BG95-M3.pdf --mod BG95
ds index ~/datasheets/SIM7000G.pdf --mod SIM7000G
ds buscar "soporta banda B28 700 MHz"
ds comparar "bandas LTE soportadas" BG95 SIM7000G
```

## Requisitos (ya presentes en T-1000)

- `pdftotext` (poppler) en el proot.
- Python: `numpy`.
- Termux: `llama-cpp` + `llama-cpp-backend-vulkan`, y el modelo
  `~/Models/nomic-embed-text-v1.5.Q4_K_M.gguf` (84 MB). Se invoca con el truco de
  entorno de Termux (`unset LD_LIBRARY_PATH`, PATH/PREFIX de Termux).

## Notas

- PDFs **escaneados** (solo imagen) no traen texto → haría falta OCR (no incluido).
- El índice vive en `index.db` (SQLite, fuera de git). Los PDF tampoco van al repo.
- Determinista = recupera, no genera. Si querés una respuesta **redactada**, pasá
  los pasajes citados a un modelo grande/cloud; el núcleo queda verificable.
