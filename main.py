from fastapi import FastAPI, Request

app = FastAPI()


@app.get("/")
async def root():
    return {"message": "Welcome to our API!"}


@app.get("/reverse/")
async def reverse(text: str):
    return {"response": text[::-1]}
