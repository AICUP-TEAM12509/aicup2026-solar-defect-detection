from aicup_solar.gpu_guard import compute_pids


def test_wddm_desktop_is_not_a_training_process_but_cuda_and_python_are():
    table='''
|    0   N/A  N/A           11728    C+G   ...Chrome/Application/chrome.exe      N/A      |
|    0   N/A  N/A           12345      C   python                                    N/A  |
|    0   N/A  N/A           54321    C+G   ...Anaconda/envs/aicup/python.exe      N/A      |
|    0   N/A  N/A           34567    C+G   ...Ollama/llama-server.exe            N/A      |
'''
    assert compute_pids(table)==[12345,54321,34567]
