from django.shortcuts import render
from .services import send_message_to_gemini

# Create your views here.
def chat_view(request):
    response=None
    if request.method == "POST":
        user_input = request.POST.get("user_input")
        response=send_message_to_gemini(user_input)
    return render(request,'chat.html',{'response':response})