/**
 * @file texture.frag
 * @brief Texture display fragment shader
 * 
 * Samples a texture and outputs the color directly.
 * Used for displaying the IR simulation results.
 */

#version 330 core

in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D uTexture;

void main() {
    FragColor = texture(uTexture, TexCoord);
}


