"""Release the four incoming benchmark requests to the stock router together."""

from slora.server import api_server
from slora.server.router import manager


BATCH_SIZE = 4


def start_batch_router(*args):
    add_request = manager.RouterManager.add_req
    pending = []

    def enqueue_together(router, *request):
        if router.running_batch is not None or router.req_queue.waiting_req_list:
            raise RuntimeError("A prior batch is still being served")
        pending.append(request)
        if len(pending) == BATCH_SIZE:
            for item in pending:
                add_request(router, *item)
            pending.clear()

    manager.RouterManager.add_req = enqueue_together
    return manager.start_router_process(*args)


if __name__ == "__main__":
    api_server.torch.multiprocessing.set_start_method("spawn")
    api_server.start_router_process = start_batch_router
    api_server.main()
