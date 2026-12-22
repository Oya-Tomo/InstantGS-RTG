#include <Python.h>
#include <cuda.h>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

namespace
{
struct ReleaseGIL
{
	PyThreadState* state = PyEval_SaveThread();
	~ReleaseGIL() { PyEval_RestoreThread(state); }
};

template <typename Function, typename... Args>
void driverCall(void* driver, const char* name, Args... args)
{
	const auto function = reinterpret_cast<Function>(dlsym(driver, name));
	if (!function)
		throw std::runtime_error(std::string(name) + ": " + dlerror());
	const CUresult status = function(args...);
	if (status != CUDA_SUCCESS)
	{
		const char* text;
		driverCall<decltype(&cuGetErrorString)>(driver, "cuGetErrorString", status, &text);
		throw std::runtime_error(std::string(name) + ": " + text);
	}
}

PyObject* retainCudaContext(PyObject*, PyObject* args)
{
	int ordinal;
	if (!PyArg_ParseTuple(args, "i:retain_cuda_context", &ordinal))
		return nullptr;

	try
	{
		const ReleaseGIL unlocked;
		static void* const driver = [] {
			void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
			if (!library)
				throw std::runtime_error(dlerror());
			return library;
		}();
		CUdevice device;
		CUcontext context;
		driverCall<decltype(&cuInit)>(driver, "cuInit", 0u);
		driverCall<decltype(&cuDeviceGet)>(driver, "cuDeviceGet", &device, ordinal);
		driverCall<decltype(&cuDevicePrimaryCtxRetain)>(driver, "cuDevicePrimaryCtxRetain", &context, device);
	}
	catch (const std::exception& error)
	{
		PyErr_SetString(PyExc_RuntimeError, error.what());
		return nullptr;
	}
	Py_RETURN_NONE;
}

PyMethodDef methods[] = {{"retain_cuda_context", retainCudaContext, METH_VARARGS, nullptr}, {}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "instantgs_cuda_context", nullptr, -1, methods};
}

PyMODINIT_FUNC PyInit_instantgs_cuda_context()
{
	return PyModule_Create(&module);
}
